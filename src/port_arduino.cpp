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
/* clock configuration                                                  */
/* ------------------------------------------------------------------ */
/*
 * STM32duino's default for this board runs the PLL from the internal HSI:
 * 8 MHz / 2 * 16 = 64 MHz. The Nucleo-F103RB can do 72 MHz, because the
 * ST-LINK feeds an 8 MHz clock into OSC_IN -- note that is a clock signal,
 * not a crystal, so HSE must be started in BYPASS mode. 8 MHz * 9 = 72 MHz.
 *
 * The core declares SystemClock_Config() weak, so defining it here (with C
 * linkage -- the same mangling trap as setup/loop) replaces it.
 *
 * If HSE fails to start, this falls back to the 64 MHz HSI configuration
 * rather than hanging. Boards differ in how the ST-LINK clock is routed, and
 * a board that silently runs slower is far easier to diagnose than one that
 * never boots -- port_clock_hz() reports which you actually got.
 */
extern "C" void SystemClock_Config(void)
{
    RCC_OscInitTypeDef osc = {};
    RCC_ClkInitTypeDef clk = {};

    /* Preferred: HSE bypass 8 MHz -> PLL x9 -> 72 MHz */
    osc.OscillatorType   = RCC_OSCILLATORTYPE_HSE;
    osc.HSEState         = RCC_HSE_BYPASS;
    osc.HSEPredivValue   = RCC_HSE_PREDIV_DIV1;
    osc.PLL.PLLState     = RCC_PLL_ON;
    osc.PLL.PLLSource    = RCC_PLLSOURCE_HSE;
    osc.PLL.PLLMUL       = RCC_PLL_MUL9;

    if (HAL_RCC_OscConfig(&osc) != HAL_OK) {
        /* Fallback: HSI/2 * 16 -> 64 MHz (the core's default) */
        RCC_OscInitTypeDef hsi = {};
        hsi.OscillatorType      = RCC_OSCILLATORTYPE_HSI;
        hsi.HSIState            = RCC_HSI_ON;
        hsi.HSICalibrationValue = RCC_HSICALIBRATION_DEFAULT;
        hsi.PLL.PLLState        = RCC_PLL_ON;
        hsi.PLL.PLLSource       = RCC_PLLSOURCE_HSI_DIV2;
        hsi.PLL.PLLMUL          = RCC_PLL_MUL16;
        if (HAL_RCC_OscConfig(&hsi) != HAL_OK) {
            return;             /* leave whatever the core set up */
        }
    }

    clk.ClockType      = RCC_CLOCKTYPE_HCLK   | RCC_CLOCKTYPE_SYSCLK
                       | RCC_CLOCKTYPE_PCLK1  | RCC_CLOCKTYPE_PCLK2;
    clk.SYSCLKSource   = RCC_SYSCLKSOURCE_PLLCLK;
    clk.AHBCLKDivider  = RCC_SYSCLK_DIV1;
    clk.APB1CLKDivider = RCC_HCLK_DIV2;   /* APB1 is limited to 36 MHz */
    clk.APB2CLKDivider = RCC_HCLK_DIV1;

    /* 2 wait states covers anything above 48 MHz, so this is correct for
     * both the 72 MHz and the 64 MHz outcome. */
    HAL_RCC_ClockConfig(&clk, FLASH_LATENCY_2);
}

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

/*
 * NOTE the extern "C". STM32duino's main.cpp looks for `setup` and `loop` as
 * unmangled C symbols; defining them as ordinary C++ functions here emits
 * _Z5setupv instead and the link fails with "undefined reference to setup".
 *
 * This is core-specific, not universal -- the ESP32 core declares them with
 * C++ linkage, where adding extern "C" causes the opposite error.
 */
extern "C" void setup(void)
{
    app_run();          /* never returns */
}

extern "C" void loop(void)
{
    /* unreachable */
}