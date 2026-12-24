/* port_arduino.cpp -- port layer for PlatformIO + Arduino framework on a
 * Nucleo-F103RB.
 *
 * On Nucleo boards STM32duino maps `Serial` to USART2, which is wired to the
 * ST-LINK's virtual COM port. So serial comes back over the same USB cable
 * that flashes the board -- no extra adapter needed.
 *
 * This is the ONLY file that knows about Arduino or about STM32. The
 * inference engine (nn.c) and the application logic (app.c) are plain C99
 * and compile unchanged on a PC. Moving to the stm32cube framework, or to a
 * different board, means rewriting this file and nothing else.
 */

#include <Arduino.h>

#include "port.h"      /* has its own extern "C" guards */

/* ------------------------------------------------------------------ */
/* cycle counter                                                        */
/* ------------------------------------------------------------------ */
/*
 * The Cortex-M3 Data Watchpoint and Trace unit has a free-running 32-bit
 * counter that increments once per core clock. It is the most precise timing
 * tool on this chip, and both Arduino and CubeMX leave it switched off.
 *
 * At 72 MHz it wraps roughly every 59.6 seconds -- far longer than any single
 * inference -- so plain unsigned subtraction always gives a correct delta,
 * even across a wrap.
 *
 * Cortex-M0 and M0+ have no DWT at all. A port to one of those needs a
 * hardware timer instead, which is why this lives behind port_cycles().
 */

static bool dwt_start(void)
{
    CoreDebug->DEMCR |= CoreDebug_DEMCR_TRCENA_Msk;
    DWT->CYCCNT = 0;
    DWT->CTRL  |= DWT_CTRL_CYCCNTENA_Msk;

    /* Confirm it actually ticks. On some parts the counter stays frozen
     * unless a debugger has been attached, and silently reporting zero
     * cycles for every inference would be worse than reporting a failure. */
    uint32_t a = DWT->CYCCNT;
    for (volatile int i = 0; i < 100; ++i) { }
    return DWT->CYCCNT != a;
}

static bool dwt_ok = false;

/* ------------------------------------------------------------------ */

void port_init(void)
{
    Serial.begin(115200);

    pinMode(LED_BUILTIN, OUTPUT);
    digitalWrite(LED_BUILTIN, LOW);

    dwt_ok = dwt_start();
}

void port_putc(uint8_t c)
{
    Serial.write(c);
}

uint8_t port_getc(void)
{
    while (Serial.available() <= 0) {
        /* spin: this firmware has nothing else to do while idle */
    }
    return (uint8_t)Serial.read();
}

uint32_t port_cycles(void)
{
    if (dwt_ok) {
        return DWT->CYCCNT;
    }
    /* Fallback: microsecond timer scaled to cycles. ~72x coarser, but the
     * measurement still works and you are told which one you got. */
    return (uint32_t)micros() * (SystemCoreClock / 1000000UL);
}

uint32_t port_clock_hz(void)
{
    return SystemCoreClock;
}

void port_led(int on)
{
    digitalWrite(LED_BUILTIN, on ? HIGH : LOW);
}

/* True if timing came from the real cycle counter rather than the fallback.
 * app.c reports this in the banner so you never mistake coarse timing for
 * fine timing. */
int port_timing_is_exact(void)
{
    return dwt_ok ? 1 : 0;
}

/* ------------------------------------------------------------------ */
/* Arduino supplies main(); hand control straight to the application.    */

void setup(void)
{
    app_run();          /* never returns */
}

void loop(void)
{
    /* unreachable */
}
