/* port.h -- the only four things main.c needs from the hardware.
 *
 * Keeping this interface tiny means main.c is pure logic: it compiles
 * unchanged on your laptop (see port_host.c) and on the F103 (see
 * port_stm32f1.c). If you later move to a different board, this is the only
 * file you rewrite.
 */
#ifndef PORT_H
#define PORT_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Bring up the clock, UART and cycle counter. Call once, first. */
void     port_init(void);

/* Blocking single-byte UART I/O. */
void     port_putc(uint8_t c);
uint8_t  port_getc(void);

/* Free-running CPU cycle counter. Wraps at 2^32; differences are still
 * correct across a wrap as long as you subtract with unsigned arithmetic. */
uint32_t port_cycles(void);

/* Core clock in Hz, so the host can convert cycles to microseconds. */
uint32_t port_clock_hz(void);

/* 1 if port_cycles() is a true per-clock counter, 0 if it is a coarser
 * fallback. Reported in the banner so a coarse measurement is never mistaken
 * for a fine one. */
int      port_timing_is_exact(void);

/* Optional: toggle the on-board LED (PA5 on a Nucleo-F103RB). */
void     port_led(int on);

/* Defined in app.c. Declared here so the C++ port file can call it without
 * writing its own extern "C" wrapper. Never returns. */
void     app_run(void);

#ifdef __cplusplus
}
#endif

#endif /* PORT_H */
