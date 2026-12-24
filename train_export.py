#!/usr/bin/env python3
"""
train_export.py -- train a small MLP on the 8x8 digits dataset, quantise it to
int8, and emit C headers for the STM32F103RB.

The quantisation scheme is deliberately simple and *exactly* reproducible in
integer C, so the on-device result can be checked against this script:

  input   : x_q  = round(x * 127/16)                 (x is 0..16)  -> int8
  weights : w_q  = round(w / s_w),  s_w = max|w|/127               -> int8
  layer 1 : acc  = sum(w1_q * x_q) + b1_q            (int32)
            h_q  = clamp(relu(acc) >> SHIFT1, 0, 127)              -> int8
  layer 2 : acc2 = sum(w2_q * h_q) + b2_q            (int32)
            pred = argmax(acc2)

SHIFT1 is chosen by calibration so the hidden layer uses the int8 range well.
No floating point is needed on the device.

Usage:
    python3 train_export.py                  # 32 hidden units (default)
    python3 train_export.py --hidden 16      # for the size/accuracy sweep
    python3 train_export.py --sweep          # train 8,16,32,64 and tabulate
"""

import argparse
import sys

import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier

IN_DIM = 64
OUT_DIM = 10
SEED = 0
N_TEST_VECTORS = 64          # test vectors embedded in the firmware


# ----------------------------------------------------------------------------
# quantisation helpers
# ----------------------------------------------------------------------------

def quantise_symmetric(w):
    """Symmetric per-tensor int8 quantisation. Returns (int8 array, scale)."""
    amax = np.abs(w).max()
    if amax == 0.0:
        return np.zeros_like(w, dtype=np.int8), 1.0
    scale = amax / 127.0
    q = np.clip(np.round(w / scale), -127, 127).astype(np.int8)
    return q, scale


def quantise_input(x):
    """digits pixels are 0..16 -> 0..127."""
    return np.clip(np.round(x * (127.0 / 16.0)), 0, 127).astype(np.int8)


def pick_shift(w1_q, b1_q, x_q, target_max=127):
    """
    Choose SHIFT1 so the 99.9th percentile of the post-ReLU accumulator maps
    close to target_max. Guarantees the hidden activations span int8 without
    clipping the bulk of the distribution.
    """
    acc = x_q.astype(np.int32) @ w1_q.astype(np.int32).T + b1_q.astype(np.int32)
    acc = np.maximum(acc, 0)
    hi = np.percentile(acc[acc > 0], 99.9) if (acc > 0).any() else 1.0
    shift = 0
    while (hi / (2 ** shift)) > target_max and shift < 31:
        shift += 1
    return shift


# ----------------------------------------------------------------------------
# the integer model -- this is the reference the C code must reproduce
# ----------------------------------------------------------------------------

def int_forward(x_q, w1_q, b1_q, shift1, w2_q, b2_q):
    """Pure-integer forward pass, vectorised over a batch. Mirrors nn.c."""
    acc = x_q.astype(np.int32) @ w1_q.astype(np.int32).T + b1_q.astype(np.int32)
    h = np.clip(np.maximum(acc, 0) >> shift1, 0, 127).astype(np.int32)
    acc2 = h @ w2_q.astype(np.int32).T + b2_q.astype(np.int32)
    return acc2


def build(hidden, verbose=True):
    digits = load_digits()
    X, y = digits.data, digits.target
    Xtr, Xte, ytr, yte = train_test_split(
        X, y, test_size=0.25, random_state=SEED, stratify=y
    )

    clf = MLPClassifier(
        hidden_layer_sizes=(hidden,),
        activation="relu",
        solver="adam",
        alpha=1e-3,
        max_iter=2000,
        random_state=SEED,
    )
    # scale to 0..1 for training stability; quantisation undoes this
    clf.fit(Xtr / 16.0, ytr)
    acc_float = clf.score(Xte / 16.0, yte)

    # sklearn stores coefs as (in, out); we want (out, in) for row-major MAC
    w1 = clf.coefs_[0].T * (16.0 / 127.0)   # fold the input rescale into w1
    b1 = clf.intercepts_[0]
    w2 = clf.coefs_[1].T
    b2 = clf.intercepts_[1]

    w1_q, s_w1 = quantise_symmetric(w1)
    w2_q, s_w2 = quantise_symmetric(w2)

    Xtr_q = quantise_input(Xtr)
    Xte_q = quantise_input(Xte)

    # bias for layer 1 lives in the accumulator's units: s_x * s_w1, s_x = 1
    b1_q = np.clip(np.round(b1 / s_w1), -(2**30), 2**30).astype(np.int32)

    shift1 = pick_shift(w1_q, b1_q, Xtr_q)

    # layer-2 bias units: (hidden activation scale) * s_w2.
    # hidden scale = s_w1 * 2**shift1, so:
    b2_q = np.clip(
        np.round(b2 / (s_w2 * s_w1 * (2 ** shift1))), -(2**30), 2**30
    ).astype(np.int32)

    pred_int = int_forward(Xte_q, w1_q, b1_q, shift1, w2_q, b2_q).argmax(axis=1)
    acc_int = float((pred_int == yte).mean())

    flash = w1_q.size + w2_q.size + 4 * (b1_q.size + b2_q.size)

    if verbose:
        print(f"hidden={hidden:3d}  float={acc_float*100:5.2f}%  "
              f"int8={acc_int*100:5.2f}%  shift1={shift1}  "
              f"weights={flash} B")

    return dict(
        hidden=hidden, w1_q=w1_q, b1_q=b1_q, w2_q=w2_q, b2_q=b2_q,
        shift1=shift1, acc_float=acc_float, acc_int=acc_int, flash=flash,
        Xte_q=Xte_q, yte=yte,
    )


# ----------------------------------------------------------------------------
# C emission
# ----------------------------------------------------------------------------

def c_array(name, arr, ctype):
    body, line = [], "    "
    for v in arr.flatten():
        tok = f"{int(v)},"
        if len(line) + len(tok) > 96:
            body.append(line)
            line = "    "
        line += tok + " "
    if line.strip():
        body.append(line)
    return (f"const {ctype} {name}[{arr.size}] = {{\n"
            + "\n".join(body) + "\n};\n")


def emit_model(m, header="model.h", source="model.c"):
    """Header declares, source defines -- so both nn.c and main.c can include
    the header without the linker seeing duplicate symbols."""
    with open(header, "w") as f:
        f.write(f"""/* model.h -- generated by train_export.py. Do not edit by hand.
 *
 * MLP {IN_DIM} -> {m['hidden']} -> {OUT_DIM}, int8 weights, int32 bias.
 * Host float accuracy : {m['acc_float']*100:.2f}%
 * Host int8  accuracy : {m['acc_int']*100:.2f}%
 * Weight bytes        : {m['flash']}
 */
#ifndef MODEL_H
#define MODEL_H

#include <stdint.h>

#define NN_IN_DIM   {IN_DIM}
#define NN_HID_DIM  {m['hidden']}
#define NN_OUT_DIM  {OUT_DIM}
#define NN_SHIFT1   {m['shift1']}

/* Accuracy measured on the host for this exact integer pipeline. The device
 * must reproduce it to the sample. */
#define NN_HOST_INT8_ACCURACY_PCT  {m['acc_int']*100:.2f}f

extern const int8_t  nn_w1[{m['w1_q'].size}];
extern const int32_t nn_b1[{m['b1_q'].size}];
extern const int8_t  nn_w2[{m['w2_q'].size}];
extern const int32_t nn_b2[{m['b2_q'].size}];

#endif /* MODEL_H */
""")
    print(f"wrote {header}")

    with open(source, "w") as f:
        f.write('/* model.c -- generated by train_export.py. Do not edit by hand. */\n\n')
        f.write('#include "model.h"\n\n')
        f.write(c_array("nn_w1", m["w1_q"], "int8_t"))
        f.write("\n")
        f.write(c_array("nn_b1", m["b1_q"], "int32_t"))
        f.write("\n")
        f.write(c_array("nn_w2", m["w2_q"], "int8_t"))
        f.write("\n")
        f.write(c_array("nn_b2", m["b2_q"], "int32_t"))
    print(f"wrote {source}")


def emit_test_vectors(m, header="test_vectors.h", source="test_vectors.c",
                      n=N_TEST_VECTORS):
    rng = np.random.default_rng(SEED)
    idx = rng.choice(len(m["yte"]), size=min(n, len(m["yte"])), replace=False)
    X = m["Xte_q"][idx]
    y = m["yte"][idx]
    logits = int_forward(X, m["w1_q"], m["b1_q"], m["shift1"],
                         m["w2_q"], m["b2_q"])
    pred = logits.argmax(axis=1)
    best = logits.max(axis=1)

    with open(header, "w") as f:
        f.write(f"""/* test_vectors.h -- generated by train_export.py.
 *
 * {len(idx)} samples with the host's integer prediction AND the winning
 * logit, so the device can verify its arithmetic exactly, not just its
 * accuracy. Any mismatch is a bug in nn.c, not a quantisation effect.
 */
#ifndef TEST_VECTORS_H
#define TEST_VECTORS_H

#include <stdint.h>

#define TV_COUNT  {len(idx)}

extern const int8_t  tv_input[{X.size}];
extern const int32_t tv_label[{len(idx)}];
extern const int32_t tv_expect_pred[{len(idx)}];
extern const int32_t tv_expect_logit[{len(idx)}];

#endif /* TEST_VECTORS_H */
""")
    print(f"wrote {header} ({len(idx)} vectors)")

    with open(source, "w") as f:
        f.write('/* test_vectors.c -- generated by train_export.py. */\n\n')
        f.write('#include "test_vectors.h"\n\n')
        f.write(c_array("tv_input", X, "int8_t"))
        f.write("\n")
        f.write(c_array("tv_label", y.astype(np.int32), "int32_t"))
        f.write("\n")
        f.write(c_array("tv_expect_pred", pred.astype(np.int32), "int32_t"))
        f.write("\n")
        f.write(c_array("tv_expect_logit", best.astype(np.int32), "int32_t"))
    print(f"wrote {source}")


def emit_dataset(m, path="eval_set.csv"):
    """Full held-out test set, for streaming to the device over UART."""
    with open(path, "w") as f:
        for xi, yi in zip(m["Xte_q"], m["yte"]):
            f.write(",".join(str(int(v)) for v in xi) + f",{int(yi)}\n")
    print(f"wrote {path} ({len(m['yte'])} samples)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hidden", type=int, default=32)
    ap.add_argument("--sweep", action="store_true",
                    help="train several widths and print the tradeoff table")
    ap.add_argument("--pio", action="store_true",
                    help="write headers to include/ and sources to src/, "
                         "matching the PlatformIO layout")
    args = ap.parse_args()

    if args.sweep:
        print("\nwidth  float%  int8%    drop   weightB  MACs/inference")
        print("-" * 58)
        for h in (8, 16, 32, 64):
            m = build(h, verbose=False)
            macs = IN_DIM * h + h * OUT_DIM
            print(f"{h:5d}  {m['acc_float']*100:6.2f}  {m['acc_int']*100:6.2f}  "
                  f"{(m['acc_float']-m['acc_int'])*100:+5.2f}  "
                  f"{m['flash']:7d}  {macs:8d}")
        print("\nPick a width, then rerun with --hidden <w> to emit headers.")
        return 0

    m = build(args.hidden)

    if args.pio:
        import os
        os.makedirs("include", exist_ok=True)
        os.makedirs("src", exist_ok=True)
        inc, srcd = "include/", "src/"
    else:
        inc, srcd = "", ""

    emit_model(m, header=inc + "model.h", source=srcd + "model.c")
    emit_test_vectors(m,
                      header=inc + "test_vectors.h",
                      source=srcd + "test_vectors.c")
    emit_dataset(m)
    return 0


if __name__ == "__main__":
    sys.exit(main())
