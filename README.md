# TinyML digit classifier on an STM32 Nucleo-F103RB

An int8 neural network running on a Cortex-M3 with **20 KB of RAM, 128 KB of
flash, and no floating-point unit** — classifying 8×8 handwritten digits at up
to 6,100 inferences per second.

**No extra hardware.** Just the board and the USB cable it ships with.

Inspired by the [MLSysBook](https://mlsysbook.ai/kits/) kit labs, which assume
a camera or a microphone and so don't cover this board. The dataset ships
inside scikit-learn; the laptop feeds images over the ST-LINK's virtual COM
port and the board does the inference.

The point isn't that a neural network runs. It's the measurement: **accuracy,
flash footprint, latency, and what you actually trade between them.**

---

## Results

Measured on hardware, 450 held-out samples per row, 72 MHz, `-O2`, weights in
flash.

| hidden | MACs | float acc | **device acc** | cycles | **µs** | cyc/MAC | inf/s | flash B | RAM B |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 8  | 592   | 96.00% | 94.89% | 11,789 | 163.7   | 19.91 | 6,107 | 18,676 | 1,152 |
| 16 | 1,184 | 96.89% | 94.89% | 23,197 | 322.2   | 19.59 | 3,104 | 19,300 | 1,160 |
| 32 | 2,368 | 97.33% | 95.33% | 46,013 | 639.1   | 19.43 | 1,565 | 20,548 | 1,176 |
| 64 | 4,736 | 97.33% | 96.44% | 91,726 | 1,274.0 | 19.37 | 785   | 23,044 | 1,208 |

<img width="1152" height="736" alt="image" src="https://github.com/user-attachments/assets/babf2263-2e76-463b-a6ce-b1f50d5d7a80" />
<img width="1152" height="640" alt="image" src="https://github.com/user-attachments/assets/571274bb-9d7d-459d-a531-a6d00d89157a" />



On-device accuracy matches the host-side integer reference **exactly** at every
width — same images right, same images wrong. The board also verifies its own
arithmetic against 64 embedded test vectors at boot, comparing raw logit values
rather than just predicted classes.

---

## What the measurements showed

### 1. Width 16 is strictly dominated

Same accuracy as width 8 — 94.89%, identical to the sample — for **double the
latency** and more flash. There is no deployment scenario that prefers it.

From the laptop alone, width 16 looked like a sensible middle option: its
*float* accuracy was higher than width 8's (96.89% vs 96.00%). Quantisation
erased that advantage entirely. Only measuring both axes on real hardware
revealed that the extra compute bought nothing.

**Float accuracy is a poor guide to deployed accuracy.** If you intend to ship
quantised, you have to choose your model size quantised.

### 2. Accuracy barely moves across an 8× latency range

With 450 test samples the binomial standard error is **±1.03pp**. So:

| comparison | difference | verdict |
|---|---|---|
| 8 vs 16 | 0.00pp (identical) | solid |
| 8 vs 32 | +0.44pp — two images | noise |
| 32 vs 64 | +1.11pp — five images | ~1 SE, suggestive at best |

The defensible claim is not "bigger is better". It is that **accuracy varies by
about 1.5pp across an 8× range of model size and latency, and most of that
variation is not statistically distinguishable.** On this task you can be eight
times faster for a cost you would struggle to prove exists.

### 3. Operand placement costs 18% — flash vs RAM

Two measurements that should have agreed, didn't:

| input array lives in | cycles |
|---|---|
| flash (`const` test vectors) | 56,397 |
| RAM (stack buffer from UART) | 46,048 |

Identical code, identical model, **18% apart**.

At 72 MHz the F103's flash needs 2 wait states — but the deeper cost is that
instruction fetch and constant data share one prefetch buffer. Every weight or
input byte read from flash interrupts the instruction prefetch stream, so you
pay the wait states *and* stall refilling the pipeline.

Set `-DNN_WEIGHTS_IN_RAM=1` in `platformio.ini` to move the weights into RAM
too and measure the rest of this effect.

### 4. The framework default cost 12.5% of the clock

STM32duino configures this board's PLL from the internal HSI: 8 MHz / 2 × 16 =
**64 MHz**. The Nucleo-F103RB can run at 72 MHz, because the ST-LINK feeds an
8 MHz clock into OSC_IN — a clock signal, not a crystal, so HSE must start in
**bypass** mode. 8 MHz × 9 = 72 MHz.

`SystemClock_Config()` in `src/port_arduino.cpp` overrides it, with a fallback
to the 64 MHz HSI configuration if HSE fails to start, since the solder-bridge
routing varies between board revisions. `port_clock_hz()` reports which you
actually got.

Confirming the mechanism: cycle count was unchanged (56,397 → 56,348, within
jitter) while wall-clock time dropped 11.2%. Same instructions, same wait
states, faster clock.

### 5. Cycles per MAC falls as the model grows

19.91 → 19.59 → 19.43 → 19.37, monotonic across four widths. Fixed per-output
overhead — bias load, ReLU, requantising shift, outer loop — amortises over
longer inner loops.

Shrinking a model buys slightly *less* speed than its MAC count implies. Worth
knowing before someone suggests halving a model to double throughput.

---

## Quick start

```bash
pip install platformio scikit-learn numpy pyserial matplotlib

python train_export.py --hidden 32 --pio    # train, quantise, emit C
pio run -t upload                           # build and flash
pio device monitor                          # watch it boot
```

On boot the board replays 64 embedded test vectors and checks its arithmetic
against the host reference. **LD2 solid = verified. Blinking = mismatch** —
read the `SELFTEST` line on the monitor.

Then evaluate the full held-out set:

```bash
python bench.py --port COM5          # /dev/ttyACM0 on Linux
```

Reproduce the whole results table:

```bash
python sweep.py --port COM5          # all four widths, writes sweep_results.csv
python plot_sweep.py                 # regenerates both figures
```

---

## Verify on your laptop first

Everything except `port_arduino.cpp` compiles and runs on a PC. If this passes,
any wrong answer on hardware is a wiring or framework problem, not a model
problem — which halves your debugging surface.

```bash
gcc -O2 -Wall -std=c99 -Iinclude -o test_host \
    test_host.c src/nn.c src/model.c src/test_vectors.c
./test_host

gcc -O2 -Wall -std=c99 -Iinclude -o bench_host \
    src/app.c src/nn.c src/model.c src/test_vectors.c port_host.c
python bench.py --exec ./bench_host
```

Expected:

```
prediction match : 64 / 64
logit match      : 64 / 64
PASS -- C is bit-exact with the Python reference.

accuracy         : 95.33%  (429/450)
```

Checking the **logit value**, not just the predicted class, is the point. A
model can reach the right answer with wrong arithmetic, and that bug surfaces
later on an input you didn't test. This caught a real one during development:
with `NN_WEIGHTS_IN_RAM=1` and no `nn_init()` call, the weights are zeros —
every logit equal, argmax always 0, ~10% accuracy, no crash and no error
message.

Ignore cycle counts from the host build; it's a scaled wall clock on x86. The
banner reports `exact=0` there for that reason. On the board it reads `exact=1`.

---

## How the quantisation works

Deliberately simple, so it is exactly reproducible in integer C — which is what
lets the board check itself:

```
input   : x_q = round(x * 127/16)             x is 0..16    -> int8
weights : w_q = round(w / s_w),  s_w = max|w|/127            -> int8
layer 1 : acc = sum(w1_q * x_q) + b1_q                       -> int32
          h_q = clamp(relu(acc) >> SHIFT1, 0, 127)           -> int8
layer 2 : acc2 = sum(w2_q * h_q) + b2_q                      -> int32
          pred = argmax(acc2)
```

`SHIFT1` is picked by calibration (99.9th percentile of the activation
distribution) so the hidden layer uses the int8 range without clipping the
bulk. No floating point on the device at all.

**Accumulator sizing:** inputs ≤ 127 and weights ≤ 127, so one product is
≤ 16,129. With 64 inputs the worst case is 1,032,256 — comfortably inside
int32.

Every random seed is pinned, so the numbers above reproduce exactly.

---

## Layout

PlatformIO builds `src/` and ignores the project root, which is how the
host-only files stay out of the firmware.

| Path | What it is |
|---|---|
| `platformio.ini` | Board, framework, `-O2` |
| `src/nn.c`, `include/nn.h` | Inference engine — plain C99, no dependencies |
| `src/app.c` | Self-test and UART command loop |
| `src/port_arduino.cpp` | **The only hardware-aware file** — serial, LED, DWT, clock |
| `include/port.h` | The 6-function hardware interface |
| `src/model.*`, `src/test_vectors.*` | **Generated** by `train_export.py` |
| `train_export.py` | Trains, quantises, emits C |
| `bench.py` | Streams the eval set, reports accuracy and latency |
| `sweep.py` | Runs all widths end to end, writes CSV |
| `plot_sweep.py` | Generates both figures |
| `test_host.c`, `port_host.c` | Host-only, not built by PlatformIO |

Because `port_arduino.cpp` is the only file that knows about the hardware,
switching to the `stm32cube` framework or another board means rewriting that
one file. `nn.c` and `app.c` don't change.

---

## Honest caveats

- **The accuracy differences between widths are mostly noise.** Each row is a
  single training run on one random seed, evaluated on 450 samples. A
  multi-seed sweep with error bars would be needed to claim any width is
  genuinely more accurate than another. The error bars in the figure are
  binomial sampling error only — a **lower bound** on the real uncertainty.
- **The 8×8 digits dataset is easy.** 95% here is not comparable to 95% on
  MNIST. The task was chosen because it needs no camera, not because it's hard.
- **The constraint isn't binding.** The largest model uses 5 KB of 128 KB flash
  and 1.2 KB of 20 KB RAM. Nothing here is near the board's limits, which is
  worth stating plainly rather than implying a tight fit.
- **19.4 cycles/MAC is slow.** The floor on an M3 is nearer 4–6 — one load, one
  multiply-accumulate. The gap is loop overhead, taken branches (no loop buffer
  on M3), and flash wait states. Unexploited, not unexploitable.

The obvious extensions — multi-seed statistics, loop optimisation, larger
inputs — are left open; the measurement harness is in place for all of them.
