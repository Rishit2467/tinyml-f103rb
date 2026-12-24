/* port_host.c -- run the real main.c on your laptop.
 *
 *   gcc -O2 -std=c99 -o bench_host main.c nn.c model.c test_vectors.c port_host.c
 *   ./bench_host < /dev/null
 *
 * This lets you exercise the full firmware logic -- banner, self-test,
 * command loop -- before any hardware is involved. bench.py can also drive
 * this binary over a pipe, so you can debug the host tooling without the
 * board plugged in.
 */

/* clock_gettime needs POSIX visibility under -std=c99 */
#define _POSIX_C_SOURCE 199309L

#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#include "port.h"

#define HOST_FAKE_CLOCK_HZ  72000000u

void port_init(void)
{
    setvbuf(stdout, NULL, _IONBF, 0);
}

void port_putc(uint8_t c)
{
    fputc(c, stdout);
}

uint8_t port_getc(void)
{
    int c = fgetc(stdin);
    if (c == EOF) {
        /* Nothing more to read: exit cleanly rather than spin. */
        fflush(stdout);
        exit(0);
    }
    return (uint8_t)c;
}

uint32_t port_cycles(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    /* Pretend we tick at the F103's clock rate so the units match. */
    uint64_t ns = (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
    return (uint32_t)((ns * (HOST_FAKE_CLOCK_HZ / 1000000u)) / 1000u);
}

uint32_t port_clock_hz(void)
{
    return HOST_FAKE_CLOCK_HZ;
}

void port_led(int on)
{
    (void)on;
}

int port_timing_is_exact(void)
{
    /* The host "cycle" count is a scaled wall clock on a machine running an
     * OS. It is not a cycle count and must never be reported as one. */
    return 0;
}

/* The host build needs a real main(); on the STM32 side CubeMX provides it. */
void app_run(void);

int main(void)
{
    app_run();
    return 0;
}
