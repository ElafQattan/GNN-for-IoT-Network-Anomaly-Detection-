/* GraphSAGE inference for small microcontrollers (C99, no malloc, no libraries except libm).
 *
 * One call scores every device of one traffic window (one graph):
 *   layer 1: h_i = ReLU( b1 + W1_neigh * mean_{j in N(i)} x_j + W1_self * x_i )      (92 -> 64)
 *   layer 2: z_i =       b2 + W2_neigh * mean_{j in N(i)} h_j + W2_self * h_i        (64 -> 2)
 *   p_i = softmax(z_i)[attack] = 1 / (1 + exp(z_normal - z_attack))
 * This is exactly PyTorch Geometric's SAGEConv (mean aggregation, root weight), as trained in
 * 03_find_hacked_devices. Weights are int8 with one float scale per matrix (model_weights.h).
 * Inputs are int8 with one float scale per feature (x = xq * feature_scale).
 *
 * RAM: GNN_MAX_DEVICES * GNN_HIDDEN floats for layer 1 (64 devices -> 16 KB) + the link lists.
 */
#ifndef GNN_INFER_H
#define GNN_INFER_H
#include <stdint.h>

#ifndef GNN_MAX_DEVICES
#define GNN_MAX_DEVICES 64
#endif
#ifndef GNN_MAX_LINKS
#define GNN_MAX_LINKS 512      /* undirected links; each is used in both directions */
#endif

/* Returns 0 on success, -1 if the window is larger than GNN_MAX_DEVICES / GNN_MAX_LINKS.
 * n devices, m undirected links (src[k], dst[k]), prob_out[n] = attack probability per device. */
int gnn_forward(const int8_t *xq, const float *feature_scale, uint16_t n,
                const uint16_t *src, const uint16_t *dst, uint16_t m, float *prob_out);

#endif
