/* NUCLEO-H563ZI benchmark: Cortex-M33 at 250 MHz (HSE 8 MHz bypass, PLL1 M4 N250 P2, VOS0, 5 wait states),
   instruction cache on (reset default 2-way), SysTick suspended during measurement.
   Runs all 10 configurations twice (pass 0 cold, pass 1 warm) over the 3600-step test vector and leaves the
   results in RAM (g_res, g_status, g_cyc_ovh, g_stack_used) for STM32_Programmer_CLI to read. */
#include "stm32h5xx_hal.h"
#include "run_all.h"

#define NPASS 2
#define STATUS_DONE 0xD0E0D0E0u
#define PAINT 0xC5C5C5C5u

volatile uint32_t g_status;                 /* 0xA5A5 << 16 | pass << 8 | k while running, STATUS_DONE at the end */
volatile uint32_t g_cyc_ovh;                /* cycles of an empty measurement (two counter reads) */
volatile uint32_t g_stack_used;             /* bytes of stack used, from stack painting */
volatile uint32_t g_sysclk;                 /* HAL_RCC_GetSysClockFreq() */
result_t g_res[NPASS][NCFG];

extern uint32_t _end;                       /* end of .bss / start of heap, from the linker script */

void Error_Handler(void) { __disable_irq(); for (;;) {} }
void SysTick_Handler(void) { HAL_IncTick(); }
void HardFault_Handler(void) { g_status = 0xFA017000u; for (;;) {} }

static uint32_t cyc(void) { return DWT->CYCCNT; }

static void SystemClock_Config(void)
{
    RCC_OscInitTypeDef o = {0};
    RCC_ClkInitTypeDef c = {0};
    __HAL_PWR_VOLTAGESCALING_CONFIG(PWR_REGULATOR_VOLTAGE_SCALE0);
    while (!__HAL_PWR_GET_FLAG(PWR_FLAG_VOSRDY)) {}
    o.OscillatorType = RCC_OSCILLATORTYPE_HSE;
    o.HSEState = RCC_HSE_BYPASS_DIGITAL;
    o.PLL.PLLState = RCC_PLL_ON;
    o.PLL.PLLSource = RCC_PLL1_SOURCE_HSE;
    o.PLL.PLLM = 4; o.PLL.PLLN = 250; o.PLL.PLLP = 2; o.PLL.PLLQ = 2; o.PLL.PLLR = 2;
    o.PLL.PLLRGE = RCC_PLL1_VCIRANGE_1; o.PLL.PLLVCOSEL = RCC_PLL1_VCORANGE_WIDE; o.PLL.PLLFRACN = 0;
    if (HAL_RCC_OscConfig(&o) != HAL_OK) Error_Handler();
    c.ClockType = RCC_CLOCKTYPE_HCLK | RCC_CLOCKTYPE_SYSCLK | RCC_CLOCKTYPE_PCLK1 | RCC_CLOCKTYPE_PCLK2 | RCC_CLOCKTYPE_PCLK3;
    c.SYSCLKSource = RCC_SYSCLKSOURCE_PLLCLK;
    c.AHBCLKDivider = RCC_SYSCLK_DIV1;
    c.APB1CLKDivider = RCC_HCLK_DIV1; c.APB2CLKDivider = RCC_HCLK_DIV1; c.APB3CLKDivider = RCC_HCLK_DIV1;
    if (HAL_RCC_ClockConfig(&c, FLASH_LATENCY_5) != HAL_OK) Error_Handler();
    __HAL_FLASH_SET_PROGRAM_DELAY(FLASH_PROGRAMMING_DELAY_2);
}

static void paint_stack(void)
{
    uint32_t sp = __get_MSP();
    for (uint32_t *p = &_end; (uint32_t)p < sp - 64u; p++) *p = PAINT;
}

static uint32_t stack_used(void)
{
    extern uint32_t _estack;
    uint32_t *p = &_end;
    while ((uint32_t)p < (uint32_t)&_estack && *p == PAINT) p++;
    return (uint32_t)&_estack - (uint32_t)p;
}

int main(void)
{
    g_status = 0xA5A50000u;
    HAL_Init();
    SystemClock_Config();
    if (HAL_ICACHE_Enable() != HAL_OK) Error_Handler();
    g_sysclk = HAL_RCC_GetSysClockFreq();

    CoreDebug->DEMCR |= CoreDebug_DEMCR_TRCENA_Msk;
    DWT->CYCCNT = 0;
    DWT->CTRL |= DWT_CTRL_CYCCNTENA_Msk;

    paint_stack();
    HAL_SuspendTick();

    uint32_t ovh = 0xFFFFFFFFu;
    for (int i = 0; i < 100; i++) { uint32_t a = cyc(); uint32_t d = cyc() - a; if (d < ovh) ovh = d; }
    g_cyc_ovh = ovh;

    for (int p = 0; p < NPASS; p++)
        for (int k = 0; k < NCFG; k++) {
            g_status = 0xA5A50000u | ((uint32_t)p << 8) | (uint32_t)k;
            run_config(k, cyc, &g_res[p][k], 0);
        }

    HAL_ResumeTick();
    g_stack_used = stack_used();
    g_status = STATUS_DONE;
    for (;;) { __WFI(); }
}
