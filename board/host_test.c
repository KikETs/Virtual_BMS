/* Host (x86) check of the float32 port against the Python float64 reference: writes host_<k>.bin =
   result_t followed by the SOC trace (T x NC float32). */
#include <stdio.h>
#include <stdlib.h>
#include "run_all.h"

int main(void)
{
    float *tr = malloc(sizeof(float) * T_STEPS * NC);
    for (int k = 0; k < NCFG; k++) {
        result_t r; run_config(k, 0, &r, tr);
        char fn[64]; sprintf(fn, "host_%d.bin", k);
        FILE *f = fopen(fn, "wb"); fwrite(&r, sizeof(r), 1, f); fwrite(tr, sizeof(float), T_STEPS * NC, f); fclose(f);
        printf("cfg %d done, state %u bytes, result_t %zu bytes\n", k, r.state_bytes, sizeof(r));
    }
    free(tr);
    return 0;
}
