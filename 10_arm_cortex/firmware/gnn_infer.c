/* GraphSAGE inference, see gnn_infer.h. */
#include <math.h>
#include "gnn_infer.h"
#include "model_weights.h"

static float h1[GNN_MAX_DEVICES][GNN_HIDDEN];          /* layer-1 output of every device */
static uint16_t row_start[GNN_MAX_DEVICES + 1];        /* neighbour lists (CSR format) */
static uint16_t neighbours[2 * GNN_MAX_LINKS];
/* work buffers are static, not on the stack: Keil's default stack for this chip is only 512 bytes */
static uint16_t fill[GNN_MAX_DEVICES];
static float agg[GNN_F_IN], self[GNN_F_IN], agg2[GNN_HIDDEN];

/* neighbour lists in both directions, so mean over N(i) can be read directly */
static void build_neighbours(uint16_t n, const uint16_t *src, const uint16_t *dst, uint16_t m)
{
    uint16_t i, k;
    for (i = 0; i <= n; i++) row_start[i] = 0;
    for (k = 0; k < m; k++) { row_start[src[k] + 1]++; row_start[dst[k] + 1]++; }
    for (i = 0; i < n; i++) { row_start[i + 1] += row_start[i]; fill[i] = row_start[i]; }
    for (k = 0; k < m; k++) {
        neighbours[fill[src[k]]++] = dst[k];
        neighbours[fill[dst[k]]++] = src[k];
    }
}

int gnn_forward(const int8_t *xq, const float *feature_scale, uint16_t n,
                const uint16_t *src, const uint16_t *dst, uint16_t m, float *prob_out)
{
    uint16_t i, j, f, o, c, deg;
    if (n > GNN_MAX_DEVICES || m > GNN_MAX_LINKS) return -1;
    build_neighbours(n, src, dst, m);

    /* layer 1 */
    for (i = 0; i < n; i++) {
        deg = row_start[i + 1] - row_start[i];
        for (f = 0; f < GNN_F_IN; f++) { agg[f] = 0.0f; self[f] = xq[i * GNN_F_IN + f] * feature_scale[f]; }
        for (j = row_start[i]; j < row_start[i + 1]; j++) {
            const int8_t *xj = &xq[neighbours[j] * GNN_F_IN];
            for (f = 0; f < GNN_F_IN; f++) agg[f] += xj[f];
        }
        for (f = 0; f < GNN_F_IN; f++) agg[f] = deg ? agg[f] * feature_scale[f] / deg : 0.0f;
        for (o = 0; o < GNN_HIDDEN; o++) {
            const int8_t *wn = &W1_NEIGH[o * GNN_F_IN], *ws = &W1_SELF[o * GNN_F_IN];
            float sn = 0.0f, ss = 0.0f, v;
            for (f = 0; f < GNN_F_IN; f++) { sn += wn[f] * agg[f]; ss += ws[f] * self[f]; }
            v = B1[o] + W1_NEIGH_SCALE * sn + W1_SELF_SCALE * ss;
            h1[i][o] = v > 0.0f ? v : 0.0f;                                   /* ReLU */
        }
    }

    /* layer 2 + softmax */
    for (i = 0; i < n; i++) {
        float z[2];
        deg = row_start[i + 1] - row_start[i];
        for (o = 0; o < GNN_HIDDEN; o++) agg2[o] = 0.0f;
        for (j = row_start[i]; j < row_start[i + 1]; j++)
            for (o = 0; o < GNN_HIDDEN; o++) agg2[o] += h1[neighbours[j]][o];
        if (deg) for (o = 0; o < GNN_HIDDEN; o++) agg2[o] /= deg;
        for (c = 0; c < 2; c++) {
            const int8_t *wn = &W2_NEIGH[c * GNN_HIDDEN], *ws = &W2_SELF[c * GNN_HIDDEN];
            float sn = 0.0f, ss = 0.0f;
            for (o = 0; o < GNN_HIDDEN; o++) { sn += wn[o] * agg2[o]; ss += ws[o] * h1[i][o]; }
            z[c] = B2[c] + W2_NEIGH_SCALE * sn + W2_SELF_SCALE * ss;
        }
        prob_out[i] = 1.0f / (1.0f + expf(z[0] - z[1]));
    }
    return 0;
}
