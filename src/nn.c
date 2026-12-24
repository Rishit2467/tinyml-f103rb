/* nn.c -- int8 MLP inference. See nn.h.
 *
 * Deliberately written as plain loops with no intrinsics. On a Cortex-M3
 * there is no SIMD and no DSP extension to exploit, so this is close to
 * what you can achieve; the interesting optimisation work is in the memory
 * access pattern, not the arithmetic.
 *
 * Accumulator sizing: inputs are at most 127, weights at most 127, so one
 * product is at most 16129. With NN_IN_DIM = 64 the worst case sum is
 * 64 * 16129 = 1032256, plus bias -- comfortably inside int32. If you raise
 * NN_IN_DIM past ~130000 you would need to think about this again.
 */

#include "nn.h"

/* Clamp to the unsigned int8 range used for post-ReLU activations. */
static inline int32_t clamp_u7(int32_t v)
{
    if (v < 0)   return 0;
    if (v > 127) return 127;
    return v;
}

int nn_infer(const int8_t *input, nn_scratch_t *scratch, int32_t *logits)
{
    /* ---- layer 1: input -> hidden, ReLU, requantise ---------------- */
    for (int o = 0; o < NN_HID_DIM; ++o) {
        const int8_t *row = &nn_w1[(size_t)o * NN_IN_DIM];
        int32_t acc = nn_b1[o];

        for (int i = 0; i < NN_IN_DIM; ++i) {
            acc += (int32_t)row[i] * (int32_t)input[i];
        }

        /* ReLU before the shift, matching the Python reference. An
         * arithmetic right shift of a negative value is implementation
         * defined in C, so clamping first is not just cosmetic. */
        if (acc < 0) acc = 0;
        scratch->hidden[o] = (int8_t)clamp_u7(acc >> NN_SHIFT1);
    }

    /* ---- layer 2: hidden -> logits, argmax -------------------------- */
    int     best_idx = 0;
    int32_t best_val = 0;

    for (int o = 0; o < NN_OUT_DIM; ++o) {
        const int8_t *row = &nn_w2[(size_t)o * NN_HID_DIM];
        int32_t acc = nn_b2[o];

        for (int i = 0; i < NN_HID_DIM; ++i) {
            acc += (int32_t)row[i] * (int32_t)scratch->hidden[i];
        }

        if (logits) logits[o] = acc;

        if (o == 0 || acc > best_val) {
            best_val = acc;
            best_idx = o;
        }
    }

    return best_idx;
}
