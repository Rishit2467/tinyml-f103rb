/* nn.h -- int8 MLP inference for the STM32F103RB (and any C99 host).
 *
 * No floating point, no dynamic allocation, no dependencies beyond stdint.
 * The same source compiles on your laptop, which is how you verify the
 * device arithmetic is correct before you ever flash it.
 */
#ifndef NN_H
#define NN_H

#include <stddef.h>
#include <stdint.h>

#include "model.h"

/* Scratch buffer for hidden activations. Declared here so the caller owns the
 * memory and you can see exactly what the model costs in RAM. */
typedef struct {
    int8_t hidden[NN_HID_DIM];
} nn_scratch_t;

/*
 * Run one inference.
 *
 *   input   : NN_IN_DIM int8 values, 0..127 (quantised pixels)
 *   scratch : caller-provided working memory
 *   logits  : NN_OUT_DIM int32 outputs, or NULL if you only want the class
 *
 * Returns the predicted class index 0..NN_OUT_DIM-1.
 *
 * Bit-exact with int_forward() in train_export.py.
 */
int nn_infer(const int8_t *input, nn_scratch_t *scratch, int32_t *logits);

/* Total RAM the model needs at inference time, in bytes. */
#define NN_SCRATCH_BYTES  ((int)sizeof(nn_scratch_t))

/* Multiply-accumulates per inference -- the headline compute cost. */
#define NN_MACS  (NN_IN_DIM * NN_HID_DIM + NN_HID_DIM * NN_OUT_DIM)

#endif /* NN_H */
