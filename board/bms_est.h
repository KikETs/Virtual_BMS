/* Single-precision port of estimators.JointEKF (independent and common-state forms, constant or tabulated R0),
   the rest-time zeroing rule and the BMS decisions (SOP, SOE, balancing) of decisions.py. 12 cells, one run.
   Not ported (not used by the re-test treatments): events, capacity measurement, full-charge reset, balancing current. */
#pragma once
#include <stdint.h>

#define NC 12
#define NS (2 * NC + 2)

typedef struct { float sig_v, sig_vt, sig_iproc, sig_h, p0_z, p0_h, p0_b, p0_g, rw_b, rw_g, p0_Q, p0_R, rw_Q, rw_R; } tune_t;

typedef struct { const float *ocv, *m, *docv, *dm; float z0, dz; int G; } tables_t;

typedef struct {
    const float *zd, *cd, *zc, *cc; int nzd, ncd, nzc, ncc;
    const float *rd, *rc;          /* [NC][nzd][ncd], [NC][nzc][ncc] */
    const float *qref;             /* [NC] */
} rmap_t;

typedef struct {                   /* cell model parameters of the filter (constant) */
    float R0d0[NC], R0c0[NC], R1[NC], t1[NC], R2[NC], t2[NC], gam[NC];
    const tables_t *tab; const rmap_t *rmap; float Cn; tune_t tn;
} model_t;

typedef struct {                   /* state shared by both forms */
    float x[NS];                   /* z[0..NC), h[NC..2NC), b, g (common form only) */
    float v1[NC], v2[NC], Q[NC], rs[NC], Pt[NC][2][2], sQ[NC];
} core_t;

typedef struct { core_t c; float Pb[NC][2][2]; } ekf_ind_t;
typedef struct { core_t c; float P[NS][NS]; } ekf_com_t;

typedef struct { int in_rest; float start, acc, cur; int n; } zero_t;

void ekf_init_ind(ekf_ind_t *f, const model_t *m, const float *z0, const float *Q0);
void ekf_init_com(ekf_com_t *f, const model_t *m, const float *z0, const float *Q0);
void ekf_step_ind(ekf_ind_t *f, const model_t *m, float dt, float ia, float ii, const float *Vm);
void ekf_step_com(ekf_com_t *f, const model_t *m, float dt, float ia, float ii, const float *Vm);
void zero_init(zero_t *s);
void zero_apply(zero_t *s, int rest, float t, float *ia, float *ii);   /* in place, causal */

/* decisions from the filter state (core) with the filter's model */
void dec_sop(const core_t *c, const model_t *m, float C, float *sop_d, float *sop_c);
float dec_soe(const core_t *c, const model_t *m, float I);
void dec_balancing(const core_t *c, float *dQ);
