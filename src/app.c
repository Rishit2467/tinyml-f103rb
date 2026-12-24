/* main.c -- TinyML inference benchmark for the STM32 Nucleo-F103RB.
 *
 * Two things happen here:
 *
 *   1. On boot, the board runs the embedded test vectors and checks its own
 *      arithmetic against the host reference. No PC required. The LED goes
 *      solid on pass, blinks on fail.
 *
 *   2. It then waits for commands on the UART so bench.py can stream the
 *      full held-out set through it and collect per-inference cycle counts.
 *
 * Protocol (ASCII, line-oriented replies):
 *
 *   'B'                -> "BANNER in=<n> hid=<n> out=<n> macs=<n> ram=<n> clk=<hz>"
 *   'T'                -> "SELFTEST ok=<n> total=<n> cyc_min=<n> cyc_max=<n>"
 *   'I' + 64 raw bytes -> "P <class> C <cycles>"
 *   anything else      -> "? "
 *
 * Inputs are quantised pixels in 0..127, so every byte is 7-bit clean.
 */

#include <stdint.h>

#include "nn.h"
#include "port.h"
#include "test_vectors.h"

/* ------------------------------------------------------------------ */
/* tiny UART text helpers -- no printf, no newlib, no heap             */
/* ------------------------------------------------------------------ */

static void put_str(const char *s)
{
    while (*s) port_putc((uint8_t)*s++);
}

static void put_u32(uint32_t v)
{
    char buf[11];
    int  n = 0;

    if (v == 0) {
        port_putc('0');
        return;
    }
    while (v && n < (int)sizeof(buf)) {
        buf[n++] = (char)('0' + (v % 10u));
        v /= 10u;
    }
    while (n--) port_putc((uint8_t)buf[n]);
}

static void put_kv(const char *key, uint32_t v)
{
    put_str(key);
    port_putc('=');
    put_u32(v);
    port_putc(' ');
}

static void put_eol(void)
{
    port_putc('\r');
    port_putc('\n');
}

/* ------------------------------------------------------------------ */

static nn_scratch_t scratch;

static void cmd_banner(void)
{
    put_str("BANNER ");
    put_kv("in",   NN_IN_DIM);
    put_kv("hid",  NN_HID_DIM);
    put_kv("out",  NN_OUT_DIM);
    put_kv("macs", NN_MACS);
    put_kv("ram",  (uint32_t)(NN_SCRATCH_BYTES + NN_IN_DIM));
    put_kv("clk",  port_clock_hz());
    put_kv("exact", (uint32_t)port_timing_is_exact());
    put_eol();
}

/*
 * Self-test: replay the embedded vectors and compare both the predicted
 * class and the winning logit against what the host computed. Checking the
 * logit as well as the class matters -- a model can get the right answer
 * with wrong arithmetic, and that bug will bite you later on a harder input.
 */
static int cmd_selftest(void)
{
    int32_t  logits[NN_OUT_DIM];
    uint32_t cyc_min = 0xFFFFFFFFu;
    uint32_t cyc_max = 0u;
    uint32_t cyc_sum = 0u;
    int      ok      = 0;

    for (int t = 0; t < TV_COUNT; ++t) {
        const int8_t *x = &tv_input[(size_t)t * NN_IN_DIM];

        uint32_t t0   = port_cycles();
        int      pred = nn_infer(x, &scratch, logits);
        uint32_t dt   = port_cycles() - t0;

        if (dt < cyc_min) cyc_min = dt;
        if (dt > cyc_max) cyc_max = dt;
        cyc_sum += dt;

        if (pred == tv_expect_pred[t] && logits[pred] == tv_expect_logit[t]) {
            ok++;
        }
    }

    put_str("SELFTEST ");
    put_kv("ok",      (uint32_t)ok);
    put_kv("total",   (uint32_t)TV_COUNT);
    put_kv("cyc_min", cyc_min);
    put_kv("cyc_avg", cyc_sum / (uint32_t)TV_COUNT);
    put_kv("cyc_max", cyc_max);
    put_eol();

    return (ok == TV_COUNT);
}

static void cmd_infer(void)
{
    int8_t x[NN_IN_DIM];

    for (int i = 0; i < NN_IN_DIM; ++i) {
        x[i] = (int8_t)(port_getc() & 0x7Fu);
    }

    uint32_t t0   = port_cycles();
    int      pred = nn_infer(x, &scratch, 0);
    uint32_t dt   = port_cycles() - t0;

    put_str("P ");
    put_u32((uint32_t)pred);
    put_str(" C ");
    put_u32(dt);
    put_eol();
}

/*
 * Entry point for the application logic.
 *
 * This is NOT main(). STM32CubeIDE generates its own main() and overwrites
 * it every time you regenerate the project, so calling app_run() from inside
 * CubeMX's "USER CODE BEGIN 2" block keeps your code out of the firing line.
 * Never returns.
 */
void app_run(void)
{
    port_init();

    cmd_banner();
    int pass = cmd_selftest();

    if (pass) {
        port_led(1);                       /* solid = arithmetic verified */
    }

    for (;;) {
        /* On failure, blink while still answering commands, so you can
         * investigate over the UART instead of guessing. */
        if (!pass) {
            static uint32_t last = 0;
            static int      on   = 0;
            uint32_t        now  = port_cycles();
            if ((now - last) > (port_clock_hz() / 4u)) {
                last = now;
                on  ^= 1;
                port_led(on);
            }
        }

        uint8_t cmd = port_getc();
        switch (cmd) {
        case 'B': cmd_banner();   break;
        case 'T': cmd_selftest(); break;
        case 'I': cmd_infer();    break;
        default:
            put_str("? ");
            put_eol();
            break;
        }
    }
}
