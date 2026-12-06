/* Builds the 10 measured configurations (cell model 'cr' / 'rm' x 5 treatments) from vec.h */
#include "configs.h"
#include "vec.h"
#include <string.h>

static const tables_t TAB = { tab_ocv, tab_m, tab_docv, tab_dm, VEC_Z0, VEC_DZ, VEC_G };
static const rmap_t RM_ACC = { rm_knot_zd, rm_knot_cd, rm_knot_zc, rm_knot_cc, 18, 5, 17, 3,
                               &rm_acc_rd[0][0][0], &rm_acc_rc[0][0][0], rm_acc_qref };
static const rmap_t RM_NOM = { rm_knot_zd, rm_knot_cd, rm_knot_zc, rm_knot_cc, 18, 5, 17, 3,
                               &rm_nom_rd[0][0][0], &rm_nom_rc[0][0][0], rm_nom_qref };
static const char *TNAME[5] = { "none", "zero", "common", "common_zero", "cm_none" };

static void fill(model_t *m, const float *R0d, const float *R0c, const float *R1, const float *t1, const float *R2,
                 const float *t2, const float *gam, const float *tn)
{
    memcpy(m->R0d0, R0d, sizeof(m->R0d0)); memcpy(m->R0c0, R0c, sizeof(m->R0c0));
    memcpy(m->R1, R1, sizeof(m->R1)); memcpy(m->t1, t1, sizeof(m->t1));
    memcpy(m->R2, R2, sizeof(m->R2)); memcpy(m->t2, t2, sizeof(m->t2));
    memcpy(m->gam, gam, sizeof(m->gam));
    memcpy(&m->tn, tn, sizeof(m->tn));
    m->tab = &TAB; m->Cn = VEC_CN;
}

void get_config(int k, cfg_t *c)
{
    int rm = k / 5, t = k % 5, nom = (t == 4);
    c->model_name = rm ? "rm" : "cr"; c->treat_name = TNAME[t];
    c->common = (t == 2 || t == 3); c->zero = (t == 1 || t == 3);
    model_t *m = &c->m;
    const float *tn[2][5] = { { cr_tune_none, cr_tune_zero, cr_tune_common, cr_tune_common_zero, cr_tune_cm_none },
                              { rm_tune_none, rm_tune_zero, rm_tune_common, rm_tune_common_zero, rm_tune_cm_none } };
    if (!rm && !nom) fill(m, cr_acc_R0d, cr_acc_R0c, cr_acc_R1, cr_acc_tau1, cr_acc_R2, cr_acc_tau2, cr_acc_gamma, tn[0][t]);
    if (!rm && nom)  fill(m, cr_nom_R0d, cr_nom_R0c, cr_nom_R1, cr_nom_tau1, cr_nom_R2, cr_nom_tau2, cr_nom_gamma, tn[0][t]);
    if (rm && !nom)  fill(m, rm_acc_R0d, rm_acc_R0c, rm_acc_R1, rm_acc_tau1, rm_acc_R2, rm_acc_tau2, rm_acc_gamma, tn[1][t]);
    if (rm && nom)   fill(m, rm_nom_R0d, rm_nom_R0c, rm_nom_R1, rm_nom_tau1, rm_nom_R2, rm_nom_tau2, rm_nom_gamma, tn[1][t]);
    m->rmap = rm ? (nom ? &RM_NOM : &RM_ACC) : 0;
}

const float *vec_input(int k, float *t, float *dt, float *ia, float *ii, int *rest)
{
    *t = vec_t[k]; *dt = vec_dt[k]; *ia = vec_ia[k]; *ii = vec_ii[k]; *rest = vec_rest[k];
    return vec_vm[k];
}
const float *vec_z0_ptr(void) { return vec_z0; }
const float *vec_q0_ptr(void) { return vec_q0; }
float vec_cref(void) { return VEC_CREF; }
