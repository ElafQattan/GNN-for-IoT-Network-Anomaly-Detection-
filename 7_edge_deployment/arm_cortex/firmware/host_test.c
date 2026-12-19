/* PC check of the C inference: runs the embedded test windows and compares every attack
 * probability with the PyTorch result stored in test_windows.h.
 * Build and run (any C compiler), from 7_edge_deployment/arm_cortex/firmware:
 *   zig cc -O2 -o host_test.exe host_test.c gnn_infer.c        (or: gcc -O2 ... -lm)
 */
#include <math.h>
#include <stdio.h>
#include "gnn_infer.h"
#include "test_windows.h"

int main(void)
{
    static float p[MAX_TEST_DEVICES];
    float worst = 0.0f;
    int w, i, ok = 1;
    for (w = 0; w < N_TEST_WINDOWS; w++) {
        const test_window_t *t = &TEST_WINDOWS[w];
        int tp = 0, fp = 0, fn = 0, agree = 0;
        if (gnn_forward(t->x, FEATURE_SCALE, t->n, t->src, t->dst, t->m, p) != 0) { printf("window too large\n"); return 1; }
        for (i = 0; i < t->n; i++) {
            float d = fabsf(p[i] - t->expected[i]);
            int flag = p[i] >= 0.5f;
            if (d > worst) worst = d;
            agree += flag == (t->expected[i] >= 0.5f);
            tp += flag && t->y[i]; fp += flag && !t->y[i]; fn += !flag && t->y[i];
        }
        printf("window %u: %u devices, %u links | attackers found %d of %d, false alarms %d | "
               "same decision as PyTorch on %d of %u devices\n", t->id, t->n, t->m, tp, tp + fn, fp, agree, t->n);
        if (agree != t->n) ok = 0;
        for (i = 0; i < t->n; i++)               /* same machine-readable lines as the board */
            if (p[i] >= 0.5f || t->y[i]) printf("  P %u %d %.6f\n", t->id, i, p[i]);
    }
    printf("largest difference to PyTorch: %.2e\n", worst);
    if (worst > 1e-4f) ok = 0;
    printf(ok ? "PASS\n" : "FAIL\n");
    return ok ? 0 : 1;
}
