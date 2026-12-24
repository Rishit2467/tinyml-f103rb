/* test_host.c -- compile and run nn.c on your laptop to prove the C
 * arithmetic matches the Python reference exactly.
 *
 *   gcc -O2 -Wall -Wextra -std=c99 -o test_host test_host.c nn.c && ./test_host
 *
 * Do this BEFORE flashing anything. If this passes, any wrong answer on the
 * board is a hardware/integration bug, not a model bug -- which cuts your
 * debugging surface in half.
 */

#include <stdio.h>

#include "nn.h"
#include "test_vectors.h"

int main(void)
{
    nn_scratch_t scratch;
    int32_t      logits[NN_OUT_DIM];

    int pred_mismatch  = 0;
    int logit_mismatch = 0;
    int correct        = 0;

    for (int t = 0; t < TV_COUNT; ++t) {
        const int8_t *x = &tv_input[(size_t)t * NN_IN_DIM];

        int pred = nn_infer(x, &scratch, logits);

        if (pred != tv_expect_pred[t]) {
            if (pred_mismatch < 5) {
                printf("  [%d] prediction %d, host reference said %d\n",
                       t, pred, (int)tv_expect_pred[t]);
            }
            pred_mismatch++;
        }

        if (logits[pred] != tv_expect_logit[t]) {
            if (logit_mismatch < 5) {
                printf("  [%d] winning logit %ld, host reference said %ld\n",
                       t, (long)logits[pred], (long)tv_expect_logit[t]);
            }
            logit_mismatch++;
        }

        if (pred == tv_label[t]) correct++;
    }

    printf("\nvectors          : %d\n", TV_COUNT);
    printf("prediction match : %d / %d\n", TV_COUNT - pred_mismatch, TV_COUNT);
    printf("logit match      : %d / %d\n", TV_COUNT - logit_mismatch, TV_COUNT);
    printf("accuracy         : %.2f%% (%d correct)\n",
           100.0 * correct / TV_COUNT, correct);
    printf("model RAM        : %d B scratch + %d B input\n",
           NN_SCRATCH_BYTES, NN_IN_DIM);
    printf("MACs/inference   : %d\n", NN_MACS);

    if (pred_mismatch || logit_mismatch) {
        printf("\nFAIL -- C does not reproduce the Python reference.\n");
        return 1;
    }
    printf("\nPASS -- C is bit-exact with the Python reference.\n");
    return 0;
}
