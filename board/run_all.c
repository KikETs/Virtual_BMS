/* Shared benchmark driver for the host test and the board: runs every configuration over the test vector.
   The caller supplies a cycle counter (board: DWT->CYCCNT; host: 0) and receives per-configuration results. */
#include "run_all.h"
#include <string.h>

static ekf_ind_t F_IND;
static ekf_com_t F_COM;

void run_config(int k, uint32_t (*cyc)(void), result_t *r, float *z_trace /* T*NC or NULL */)
{
    cfg_t c; get_config(k, &c);
    zero_t zs; zero_init(&zs);
    core_t *core;
    if (c.common) { ekf_init_com(&F_COM, &c.m, vec_z0_ptr(), vec_q0_ptr()); core = &F_COM.c; }
    else          { ekf_init_ind(&F_IND, &c.m, vec_z0_ptr(), vec_q0_ptr()); core = &F_IND.c; }
    memset(r, 0, sizeof(*r));
    r->cfg = k; r->cyc_min = 0xFFFFFFFFu;
    r->state_bytes = c.common ? sizeof(ekf_com_t) : sizeof(ekf_ind_t);
    uint64_t sum = 0; uint32_t n = 0;
    for (int s = 0; s < T_STEPS; s++) {
        float t, dt, ia, ii; int rest;
        const float *vm = vec_input(s, &t, &dt, &ia, &ii, &rest);
        uint32_t a = cyc ? cyc() : 0;
        if (c.zero) zero_apply(&zs, rest, t, &ia, &ii);
        if (c.common) ekf_step_com(&F_COM, &c.m, dt, ia, ii, vm);
        else          ekf_step_ind(&F_IND, &c.m, dt, ia, ii, vm);
        uint32_t d = cyc ? cyc() - a : 0;
        if (dt > 0.f) { sum += d; n++; if (d < r->cyc_min) r->cyc_min = d; if (d > r->cyc_max) r->cyc_max = d; }
        if (z_trace) memcpy(z_trace + s * NC, core->x, NC * sizeof(float));
        if ((s + 1) % 600 == 0) memcpy(r->z_chk[(s + 1) / 600 - 1], core->x, NC * sizeof(float));
    }
    r->cyc_mean = n ? (float)((double)sum / n) : 0.f;
    r->steps = n;
    memcpy(r->Q, core->Q, sizeof(r->Q)); memcpy(r->rs, core->rs, sizeof(r->rs));
    float C = vec_cref();
    uint32_t a = cyc ? cyc() : 0;
    dec_sop(core, &c.m, C, &r->sop_d, &r->sop_c);
    r->cyc_sop = cyc ? cyc() - a : 0;
    a = cyc ? cyc() : 0;
    r->soe = dec_soe(core, &c.m, 0.5f * C);
    r->cyc_soe = cyc ? cyc() - a : 0;
    a = cyc ? cyc() : 0;
    dec_balancing(core, r->bal);
    r->cyc_bal = cyc ? cyc() - a : 0;
}
