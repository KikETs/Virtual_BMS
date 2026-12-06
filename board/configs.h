#pragma once
#include "bms_est.h"

#define NCFG 10
#define T_STEPS 3600

typedef struct { model_t m; int common, zero; const char *model_name, *treat_name; } cfg_t;

void get_config(int k, cfg_t *c);
const float *vec_input(int k, float *t, float *dt, float *ia, float *ii, int *rest);
const float *vec_z0_ptr(void);
const float *vec_q0_ptr(void);
float vec_cref(void);
