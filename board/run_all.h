#pragma once
#include <stdint.h>
#include "configs.h"

typedef struct {
    uint32_t cfg, steps, cyc_min, cyc_max, cyc_sop, cyc_soe, cyc_bal, state_bytes;
    float cyc_mean;
    float z_chk[6][NC];            /* SOC after 600, 1200, ..., 3600 steps */
    float Q[NC], rs[NC], sop_d, sop_c, soe, bal[NC];
} result_t;

void run_config(int k, uint32_t (*cyc)(void), result_t *r, float *z_trace);
