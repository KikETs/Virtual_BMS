#include "bms_est.h"
#include <math.h>
#include <string.h>

static inline float clampf(float v, float lo, float hi) { return v < lo ? lo : (v > hi ? hi : v); }
static inline float signf_(float v) { return (v > 0.f) - (v < 0.f); }

static void tab_eval(const tables_t *t, float z, float *U, float *M, float *dU, float *dM)
{
    float zmax = t->z0 + (t->G - 1) * t->dz;
    float u = (clampf(z, t->z0, zmax) - t->z0) / t->dz;
    int i = (int)floorf(u);
    if (i < 0) i = 0;
    if (i > t->G - 2) i = t->G - 2;
    float w = u - i, v = 1.f - w;
    *U = t->ocv[i] * v + t->ocv[i + 1] * w;
    *M = t->m[i] * v + t->m[i + 1] * w;
    *dU = t->docv[i] * v + t->docv[i + 1] * w;
    *dM = t->dm[i] * v + t->dm[i + 1] * w;
}

static int seg_index(const float *k, int n, float x)   /* clip(searchsorted(k, x, 'left') - 1, 0, n - 2) */
{
    int i = 0;
    while (i < n && k[i] < x) i++;
    i -= 1;
    if (i < 0) i = 0;
    if (i > n - 2) i = n - 2;
    return i;
}

static void bil(const float *tab, const float *zk, int nz, const float *ck, int nc, float z, float c,
                float *v, float *dz, float *dc)
{
    float zc = clampf(z, zk[0], zk[nz - 1]), cc = clampf(c, ck[0], ck[nc - 1]);
    int iz = seg_index(zk, nz, zc), ic = seg_index(ck, nc, cc);
    float hz = zk[iz + 1] - zk[iz], hc = ck[ic + 1] - ck[ic];
    float wz = (zc - zk[iz]) / hz, wc = (cc - ck[ic]) / hc;
    float t00 = tab[iz * nc + ic], t10 = tab[(iz + 1) * nc + ic], t01 = tab[iz * nc + ic + 1], t11 = tab[(iz + 1) * nc + ic + 1];
    *v = (1 - wz) * (1 - wc) * t00 + wz * (1 - wc) * t10 + (1 - wz) * wc * t01 + wz * wc * t11;
    *dz = ((z > zk[0]) && (z < zk[nz - 1])) ? ((1 - wc) * (t10 - t00) + wc * (t11 - t01)) / hz : 0.f;
    *dc = ((c > ck[0]) && (c < ck[nc - 1])) ? ((1 - wz) * (t01 - t00) + wz * (t11 - t10)) / hc : 0.f;
}

/* R0 of cell j at SOC z and current i (> 0 discharge); derivatives dR0/dz, dR0/di */
static void r0_eval(const model_t *m, int j, float z, float i, float *R0, float *dR0z, float *dR0i)
{
    const rmap_t *r = m->rmap;
    if (!r) {
        *R0 = i >= 0.f ? m->R0d0[j] : m->R0c0[j]; *dR0z = 0.f; *dR0i = 0.f;
        return;
    }
    float c = fabsf(i) / r->qref[j], v, dz, dc;
    if (i >= 0.f) {
        bil(r->rd + j * r->nzd * r->ncd, r->zd, r->nzd, r->cd, r->ncd, z, c, &v, &dz, &dc);
        *dR0i = dc / r->qref[j];
    } else {
        bil(r->rc + j * r->nzc * r->ncc, r->zc, r->nzc, r->cc, r->ncc, z, c, &v, &dz, &dc);
        *dR0i = -dc / r->qref[j];
    }
    *R0 = v; *dR0z = dz;
}

static void core_init(core_t *c, const model_t *m, const float *z0, const float *Q0)
{
    memset(c, 0, sizeof(*c));
    for (int j = 0; j < NC; j++) {
        c->x[j] = z0[j]; c->Q[j] = Q0[j]; c->rs[j] = 1.f;
        c->Pt[j][0][0] = (m->tn.p0_Q * Q0[j]) * (m->tn.p0_Q * Q0[j]);
        c->Pt[j][1][1] = m->tn.p0_R * m->tn.p0_R;
    }
}

void ekf_init_ind(ekf_ind_t *f, const model_t *m, const float *z0, const float *Q0)
{
    core_init(&f->c, m, z0, Q0);
    memset(f->Pb, 0, sizeof(f->Pb));
    for (int j = 0; j < NC; j++) { f->Pb[j][0][0] = m->tn.p0_z * m->tn.p0_z; f->Pb[j][1][1] = m->tn.p0_h * m->tn.p0_h; }
}

void ekf_init_com(ekf_com_t *f, const model_t *m, const float *z0, const float *Q0)
{
    core_init(&f->c, m, z0, Q0);
    memset(f->P, 0, sizeof(f->P));
    for (int j = 0; j < NC; j++) { f->P[j][j] = m->tn.p0_z * m->tn.p0_z; f->P[NC + j][NC + j] = m->tn.p0_h * m->tn.p0_h; }
    f->P[2 * NC][2 * NC] = (m->tn.p0_b * m->Cn) * (m->tn.p0_b * m->Cn);
    f->P[2 * NC + 1][2 * NC + 1] = m->tn.p0_g * m->tn.p0_g;
}

/* time update of z, h, RC voltages, sQ and the parameter covariance; returns A (hysteresis factor) and qz per cell */
static void time_update(core_t *c, const model_t *m, float dt, const float *ic, float *A, float *qz)
{
    for (int j = 0; j < NC; j++) {
        float Q = c->Q[j], i = ic[j];
        float dz = i * dt / (3600.f * Q);
        A[j] = expf(-fabsf(i) * m->gam[j] * dt / (3600.f * Q));
        c->x[j] -= dz;
        c->x[NC + j] = clampf(A[j] * c->x[NC + j] - (1.f - A[j]) * signf_(i), -1.f, 1.f);
        float a1 = expf(-dt / m->t1[j]), a2 = expf(-dt / m->t2[j]);
        c->v1[j] = a1 * c->v1[j] + m->R1[j] * (1.f - a1) * i;
        c->v2[j] = a2 * c->v2[j] + m->R2[j] * (1.f - a2) * i;
        c->sQ[j] += i * dt / (3600.f * Q * Q);
        float s = m->tn.sig_iproc * m->Cn * dt / (3600.f * Q);
        qz[j] = s * s;
        c->Pt[j][0][0] += (m->tn.rw_Q * Q) * (m->tn.rw_Q * Q);
        c->Pt[j][1][1] += m->tn.rw_R * m->tn.rw_R;
    }
}

/* per-cell parameter filter (dual EKF) with the state filter's innovation */
static void param_update(core_t *c, const model_t *m, const float *Hz, const float *R0m, const float *icI,
                         const float *e, const float *Lz)
{
    for (int j = 0; j < NC; j++) {
        float C0 = Hz[j] * c->sQ[j], C1 = -R0m[j] * icI[j];
        float (*P)[2] = c->Pt[j];
        float PC0 = P[0][0] * C0 + P[0][1] * C1, PC1 = P[1][0] * C0 + P[1][1] * C1;
        float St = C0 * PC0 + C1 * PC1 + m->tn.sig_vt * m->tn.sig_vt;
        float K0 = PC0 / St, K1 = PC1 / St;
        float r0 = C0 * P[0][0] + C1 * P[1][0], r1 = C0 * P[0][1] + C1 * P[1][1];
        c->Q[j] = clampf(c->Q[j] + K0 * e[j], 0.5f * m->Cn, 1.5f * m->Cn);
        c->rs[j] = clampf(c->rs[j] + K1 * e[j], 0.2f, 5.f);
        P[0][0] -= K0 * r0; P[0][1] -= K0 * r1; P[1][0] -= K1 * r0; P[1][1] -= K1 * r1;
        c->sQ[j] -= Lz[j] * Hz[j] * c->sQ[j];
    }
}

void ekf_step_ind(ekf_ind_t *f, const model_t *m, float dt, float ia, float ii, const float *Vm)
{
    if (dt <= 0.f) return;
    core_t *c = &f->c;
    float ic[NC], icI[NC], A[NC], qz[NC], Hz[NC], R0m[NC], e[NC], Lz[NC];
    for (int j = 0; j < NC; j++) { ic[j] = ia; icI[j] = ii; }
    time_update(c, m, dt, ic, A, qz);
    for (int j = 0; j < NC; j++) {
        float (*P)[2] = f->Pb[j];
        P[0][1] *= A[j]; P[1][0] *= A[j]; P[1][1] *= A[j] * A[j];
        P[0][0] += qz[j]; P[1][1] += m->tn.sig_h * m->tn.sig_h;
        float z = c->x[j], h = c->x[NC + j], U, M, dU, dM, dR0z, dR0i;
        r0_eval(m, j, z, icI[j], &R0m[j], &dR0z, &dR0i);
        tab_eval(m->tab, z, &U, &M, &dU, &dM);
        float R0 = R0m[j] * c->rs[j];
        e[j] = Vm[j] - (U + M * h - R0 * icI[j] - c->v1[j] - c->v2[j]);
        Hz[j] = dU + dM * h - dR0z * c->rs[j] * icI[j];
        float PH0 = P[0][0] * Hz[j] + P[0][1] * M, PH1 = P[1][0] * Hz[j] + P[1][1] * M;
        float S = Hz[j] * PH0 + M * PH1 + m->tn.sig_v * m->tn.sig_v;
        float K0 = PH0 / S, K1 = PH1 / S;
        c->x[j] += K0 * e[j]; c->x[NC + j] += K1 * e[j];
        P[0][0] -= K0 * PH0; P[0][1] -= K0 * PH1; P[1][0] -= K1 * PH0; P[1][1] -= K1 * PH1;
        P[0][1] = P[1][0] = 0.5f * (P[0][1] + P[1][0]);
        Lz[j] = K0;
    }
    param_update(c, m, Hz, R0m, icI, e, Lz);
}

/* Cholesky S = L L' in place (lower), n <= NC; returns 0 on failure */
static int chol(float S[NC][NC], int n)
{
    for (int j = 0; j < n; j++) {
        float d = S[j][j];
        for (int k = 0; k < j; k++) d -= S[j][k] * S[j][k];
        if (d <= 0.f) return 0;
        d = sqrtf(d); S[j][j] = d;
        for (int i = j + 1; i < n; i++) {
            float s = S[i][j];
            for (int k = 0; k < j; k++) s -= S[i][k] * S[j][k];
            S[i][j] = s / d;
        }
    }
    return 1;
}

void ekf_step_com(ekf_com_t *f, const model_t *m, float dt, float ia, float ii, const float *Vm)
{
    if (dt <= 0.f) return;
    core_t *c = &f->c;
    float (*P)[NS] = f->P;
    const int N = NC, n = NS, ib = 2 * NC, ig = 2 * NC + 1;
    float b = c->x[ib], g = c->x[ig];
    float ic[NC], icI[NC], A[NC], qz[NC], Hz[NC], Mv[NC], R0m[NC], e[NC], Lz[NC], H2[NC], H3[NC];
    static float GP[NC][NS], HP[NC][NS], W[NC][NS], S[NC][NC];      /* work arrays (static: not on the stack) */
    for (int j = 0; j < N; j++) { ic[j] = (ia - b) / (1.f + g); icI[j] = (ii - b) / (1.f + g); }
    time_update(c, m, dt, ic, A, qz);
    /* covariance prediction P <- F P F' + Qn with F = D + G */
    float Fd[NS], Gb[NC], Gg[NC];
    for (int a = 0; a < n; a++) Fd[a] = 1.f;
    for (int j = 0; j < N; j++) {
        Fd[N + j] = A[j];
        float s = dt / (3600.f * c->Q[j]);
        Gb[j] = s / (1.f + g); Gg[j] = s * ((ia - b) / ((1.f + g) * (1.f + g)));
    }
    for (int i = 0; i < N; i++)
        for (int a = 0; a < n; a++) GP[i][a] = Gb[i] * P[ib][a] + Gg[i] * P[ig][a];
    for (int i = 0; i < n; i++)
        for (int a = 0; a < n; a++) {
            float v = P[i][a] * Fd[i] * Fd[a];
            if (i < N) v += GP[i][a] * Fd[a];
            if (a < N) v += GP[a][i] * Fd[i];
            if (i < N && a < N) v += GP[i][ib] * Gb[a] + GP[i][ig] * Gg[a];
            P[i][a] = v;
        }
    for (int j = 0; j < N; j++) { P[j][j] += qz[j]; P[N + j][N + j] += m->tn.sig_h * m->tn.sig_h; }
    P[ib][ib] += (m->tn.rw_b * m->Cn) * (m->tn.rw_b * m->Cn);
    P[ig][ig] += m->tn.rw_g * m->tn.rw_g;
    /* measurement */
    for (int j = 0; j < N; j++) {
        float z = c->x[j], h = c->x[N + j], U, M, dU, dM, dR0z, dR0i;
        r0_eval(m, j, z, icI[j], &R0m[j], &dR0z, &dR0i);
        tab_eval(m->tab, z, &U, &M, &dU, &dM);
        float R0 = R0m[j] * c->rs[j];
        e[j] = Vm[j] - (U + M * h - R0 * icI[j] - c->v1[j] - c->v2[j]);
        Hz[j] = dU + dM * h - dR0z * c->rs[j] * icI[j];
        Mv[j] = M;
        float Ri = R0 + dR0i * c->rs[j] * icI[j];
        H2[j] = Ri / (1.f + g); H3[j] = Ri * ((ii - b) / ((1.f + g) * (1.f + g)));
    }
    for (int j = 0; j < N; j++)
        for (int a = 0; a < n; a++) HP[j][a] = Hz[j] * P[j][a] + Mv[j] * P[N + j][a] + H2[j] * P[ib][a] + H3[j] * P[ig][a];
    for (int i = 0; i < N; i++)
        for (int j = 0; j <= i; j++) {
            float s = HP[i][j] * Hz[j] + HP[i][N + j] * Mv[j] + HP[i][ib] * H2[j] + HP[i][ig] * H3[j];
            S[i][j] = s;
        }
    for (int i = 0; i < N; i++) S[i][i] += m->tn.sig_v * m->tn.sig_v;
    if (!chol(S, N)) return;                                     /* not expected; state left at the prediction */
    /* W = S^-1 HP (forward and back substitution per column) */
    for (int a = 0; a < n; a++) {
        float y[NC];
        for (int i = 0; i < N; i++) { float s = HP[i][a]; for (int k = 0; k < i; k++) s -= S[i][k] * y[k]; y[i] = s / S[i][i]; }
        for (int i = N - 1; i >= 0; i--) { float s = y[i]; for (int k = i + 1; k < N; k++) s -= S[k][i] * W[k][a]; W[i][a] = s / S[i][i]; }
    }
    for (int a = 0; a < n; a++) { float s = 0.f; for (int i = 0; i < N; i++) s += W[i][a] * e[i]; c->x[a] += s; }
    for (int a = 0; a < n; a++)
        for (int d = 0; d < n; d++) { float s = 0.f; for (int i = 0; i < N; i++) s += W[i][a] * HP[i][d]; P[a][d] -= s; }
    for (int a = 0; a < n; a++)
        for (int d = a + 1; d < n; d++) { float s = 0.5f * (P[a][d] + P[d][a]); P[a][d] = P[d][a] = s; }
    for (int j = 0; j < N; j++) Lz[j] = W[j][j];
    param_update(c, m, Hz, R0m, icI, e, Lz);
}

void zero_init(zero_t *s) { memset(s, 0, sizeof(*s)); }

void zero_apply(zero_t *s, int rest, float t, float *ia, float *ii)
{
    if (rest) {
        if (!s->in_rest) { s->in_rest = 1; s->start = t; s->acc = 0.f; s->n = 0; }
        if (t - s->start >= 60.f) { s->acc += *ii; s->n++; s->cur = s->acc / s->n; }
    } else {
        s->in_rest = 0;
    }
    *ia -= s->cur; *ii -= s->cur;
}

/* ------------------------------------------------------------------ decisions */
typedef struct { float z[NC], h[NC], v1[NC], v2[NC]; } dstate_t;

static void dstate_from(dstate_t *d, const core_t *c)
{
    for (int j = 0; j < NC; j++) { d->z[j] = c->x[j]; d->h[j] = c->x[NC + j]; d->v1[j] = c->v1[j]; d->v2[j] = c->v2[j]; }
}

/* cell voltage after dt s of constant current I from the state (decisions._v_after) */
static float v_after(const dstate_t *d, const core_t *c, const model_t *m, int j, float I, float dt)
{
    float Q = c->Q[j];
    float z = d->z[j] - I * dt / (3600.f * Q);
    float A = expf(-fabsf(I) * m->gam[j] * dt / (3600.f * Q));
    float h = A * d->h[j] - (1.f - A) * signf_(I);
    float a1 = expf(-dt / m->t1[j]), a2 = expf(-dt / m->t2[j]);
    float v1 = a1 * d->v1[j] + m->R1[j] * (1.f - a1) * I, v2 = a2 * d->v2[j] + m->R2[j] * (1.f - a2) * I;
    float U, M, dU, dM, R0, dz, di;
    tab_eval(m->tab, z, &U, &M, &dU, &dM);
    r0_eval(m, j, d->z[j], I, &R0, &dz, &di);
    R0 *= c->rs[j];
    return U + M * h - R0 * I - v1 - v2;
}

void dec_sop(const core_t *c, const model_t *m, float C, float *sop_d, float *sop_c)
{
    dstate_t d; dstate_from(&d, c);
    for (int dir = 0; dir < 2; dir++) {
        float sgn = dir ? -1.f : 1.f, hi0 = dir ? 2.f * C : 5.f * C, best = 1e30f;
        for (int j = 0; j < NC; j++) {
            float v = v_after(&d, c, m, j, sgn * hi0, 10.f);
            int full = dir ? (v <= 3.6f) : (v >= 2.5f);
            float lo = 0.f, hi = hi0;
            while (hi - lo > 0.01f * C) {
                float mid = 0.5f * (lo + hi), vm = v_after(&d, c, m, j, sgn * mid, 10.f);
                int good = dir ? (vm <= 3.6f) : (vm >= 2.5f);
                if (good) lo = mid; else hi = mid;
            }
            float cell = full ? hi0 : lo;
            if (cell < best) best = cell;
        }
        if (dir) *sop_c = best; else *sop_d = best;
    }
}

float dec_soe(const core_t *c, const model_t *m, float I)
{
    dstate_t d; dstate_from(&d, c);
    const float dt = 10.f;
    float E = 0.f;
    for (int k = 0; k < (int)(4 * 3600 / 10); k++) {
        float Vs = 0.f; int stop = 0;
        for (int j = 0; j < NC; j++) { float v = v_after(&d, c, m, j, I, dt); Vs += v; if (v <= 2.5f) stop = 1; }
        if (stop) break;
        E += I * Vs * dt / 3600.f;
        for (int j = 0; j < NC; j++) {
            float Q = c->Q[j], A = expf(-I * m->gam[j] * dt / (3600.f * Q));
            d.h[j] = A * d.h[j] - (1.f - A);
            float a1 = expf(-dt / m->t1[j]), a2 = expf(-dt / m->t2[j]);
            d.v1[j] = a1 * d.v1[j] + m->R1[j] * (1.f - a1) * I;
            d.v2[j] = a2 * d.v2[j] + m->R2[j] * (1.f - a2) * I;
            d.z[j] -= I * dt / (3600.f * Q);
        }
    }
    return E;
}

void dec_balancing(const core_t *c, float *dQ)
{
    float D[NC], mx = -1e30f;
    for (int j = 0; j < NC; j++) { D[j] = (1.f - c->x[j]) * c->Q[j]; if (D[j] > mx) mx = D[j]; }
    for (int j = 0; j < NC; j++) dQ[j] = mx - D[j];
}
