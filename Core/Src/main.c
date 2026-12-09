/* USER CODE BEGIN Header */
/**
  ******************************************************************************
  * @file           : main.c
  * @brief          : Main program body
  ******************************************************************************
  * @attention
  *
  * Copyright (c) 2026 STMicroelectronics.
  * All rights reserved.
  *
  * This software is licensed under terms that can be found in the LICENSE file
  * in the root directory of this software component.
  * If no LICENSE file comes with this software, it is provided AS-IS.
  *
  ******************************************************************************
  */
/* USER CODE END Header */
/* Includes ------------------------------------------------------------------*/
#include "main.h"
#include "usart.h"
#include "gpio.h"

/* Private includes ----------------------------------------------------------*/
/* USER CODE BEGIN Includes */
#include <string.h>
#include "fdir_engine.h"
#include "fdir_weights.h"

/* USER CODE END Includes */

/* Private typedef -----------------------------------------------------------*/
/* USER CODE BEGIN PTD */

/* USER CODE END PTD */

/* Private define ------------------------------------------------------------*/
/* USER CODE BEGIN PD */

/* USER CODE END PD */

/* Private macro -------------------------------------------------------------*/
/* USER CODE BEGIN PM */

/* USER CODE END PM */

/* Private variables ---------------------------------------------------------*/

/* USER CODE BEGIN PV */

#define DEMCR       (*(volatile uint32_t *)0xE000EDFCU)
#define DWT_CTRL    (*(volatile uint32_t *)0xE0001000U)
#define DWT_CYCCNT  (*(volatile uint32_t *)0xE0001004U)

static FDIR_SystemState_t g_fdir_sys_state;
static float               g_rx_frame[FDIR_TOTAL_CH + FDIR_CTX_DIM];
static char                g_tx_buf[224];

/* Debugger Live-Expression Telemetry & Profiling Variables */
volatile uint32_t g_boot_min_cycles      = 0U;
volatile uint32_t g_boot_avg_cycles      = 0U;
volatile uint32_t g_boot_max_cycles      = 0U;
volatile uint32_t g_boot_avg_us          = 0U;
volatile uint32_t g_last_cycles          = 0U;
volatile uint32_t g_last_us              = 0U;
volatile uint32_t g_total_steps          = 0U;
volatile uint32_t g_warn_count           = 0U;
volatile uint32_t g_crit_count           = 0U;
volatile int32_t  g_last_max_milli       = 0;
volatile int32_t  g_last_prog_milli      = 0;
volatile int32_t  g_last_sys_prog_milli  = 0;
volatile uint8_t  g_last_health_state    = 0U;
volatile int8_t   g_last_root_sub        = -1;
volatile int8_t   g_last_root_ch         = -1;

/* USER CODE END PV */

/* Private function prototypes -----------------------------------------------*/
void SystemClock_Config(void);
/* USER CODE BEGIN PFP */

/* USER CODE END PFP */

/* Private user code ---------------------------------------------------------*/
/* USER CODE BEGIN 0 */

void __libc_init_array(void) {}

static int32_t fdir_to_milli(float x)
{
  if (x >= 2000000.0f) { return 2000000000; }
  if (x <= -2000000.0f) { return -2000000000; }
  float scaled = x * 1000.0f;
  return (scaled >= 0.0f) ? (int32_t)(scaled + 0.5f) : (int32_t)(scaled - 0.5f);
}

static void fdir_set_led(bool alarm_on)
{
  /* Blue Pill PC13 LED is active-low */
  HAL_GPIO_WritePin(GPIOC, GPIO_PIN_13, alarm_on ? GPIO_PIN_RESET : GPIO_PIN_SET);
}

static char *fmt_str(char *p, const char *s)
{
  while (*s != '\0') { *p++ = *s++; }
  return p;
}

static char *fmt_u32(char *p, uint32_t v)
{
  char tmp[10];
  uint8_t n = 0U;
  do {
    tmp[n++] = (char)('0' + (v % 10U));
    v /= 10U;
  } while (v > 0U);
  while (n > 0U) { *p++ = tmp[--n]; }
  return p;
}

static char *fmt_i32(char *p, int32_t v)
{
  if (v < 0) {
    *p++ = '-';
    return fmt_u32(p, (uint32_t)(-(v + 1)) + 1U);
  }
  return fmt_u32(p, (uint32_t)v);
}

static void fdir_uart_send_str(const char *s)
{
  uint16_t len = 0U;
  while (s[len] != '\0') { len++; }
  if (len > 0U) {
    HAL_UART_Transmit(&huart1, (uint8_t *)(uintptr_t)s, len, 200U);
  }
}

/* USER CODE END 0 */

/**
  * @brief  The application entry point.
  * @retval int
  */
int main(void)
{

  /* USER CODE BEGIN 1 */

  /* USER CODE END 1 */

  /* MCU Configuration--------------------------------------------------------*/

  /* Reset of all peripherals, Initializes the Flash interface and the Systick. */
  HAL_Init();

  /* USER CODE BEGIN Init */

  /* USER CODE END Init */

  /* Configure the system clock */
  SystemClock_Config();

  /* USER CODE BEGIN SysInit */

  /* USER CODE END SysInit */

  /* Initialize all configured peripherals */
  MX_GPIO_Init();
  MX_USART1_UART_Init();
  /* USER CODE BEGIN 2 */
  /* Enable Cortex-M3 DWT Cycle Counter for exact WCET/latency profiling */
  DEMCR |= (1U << 24);
  DWT_CYCCNT = 0U;
  DWT_CTRL |= 1U;

  FDIR_SystemInit(&g_fdir_sys_state);
  fdir_set_led(false);

  uint32_t boot_sum = 0U;
  const uint32_t boot_warmup_steps = 32U;  /* Full 4-subsystem M4+M16 TCN active at t>=31 */
  const uint32_t boot_total_steps  = 36U;  /* Average across 4 TCN ticks (< 1s boot) */
  static const float boot_ctx[FDIR_CTX_DIM] = { 0.0f, 1.0f, 0.0f, 0.0f, 0.5f, 0.1f, 0.98f, 0.05f, 0.67f, 0.85f };

  for (uint32_t t = 0U; t < boot_total_steps; t++) {
    for (uint16_t i = 0U; i < FDIR_TOTAL_CH; i++) {
      g_rx_frame[i] = g_fdir_sys_cfg.sub[i >> 3U].norm_med[i & 7U];
    }
    g_rx_frame[0] += 0.02f * (float)((int32_t)(t & 7U) - 4);

    DWT_CYCCNT = 0U;
    (void)FDIR_SystemStep(&g_fdir_sys_state, &g_fdir_sys_cfg, &g_rx_frame[0], boot_ctx);
    uint32_t cyc = DWT_CYCCNT;

    if (t >= boot_warmup_steps) {
      boot_sum += cyc;
    }
  }

  g_boot_avg_cycles = boot_sum >> 2U;
  g_boot_avg_us     = g_boot_avg_cycles / 72U;

  fdir_uart_send_str("OK\r\n");

  /* Reset FDIR runtime state cleanly before entering live UART HIL / OBC loop */
  FDIR_SystemInit(&g_fdir_sys_state);
  g_total_steps = 0U;
  g_warn_count  = 0U;
  g_crit_count  = 0U;
  fdir_set_led(false);

  /* USER CODE END 2 */

  /* Infinite loop */
  /* USER CODE BEGIN WHILE */
  uint8_t sync_byte = 0U;
  const uint16_t rx_bytes = (uint16_t)((FDIR_TOTAL_CH + FDIR_CTX_DIM) * (uint16_t)sizeof(float));

  while (1)
  {
    if (HAL_UART_Receive(&huart1, &sync_byte, 1U, 100U) == HAL_OK) {
      if (sync_byte == 0xBBU) {
        FDIR_SystemInit(&g_fdir_sys_state);
        g_total_steps = 0U;
        g_warn_count  = 0U;
        g_crit_count  = 0U;
        fdir_set_led(false);
        fdir_uart_send_str("RST,OK\n");
      } else if (sync_byte == 0xCCU) {
        char *ip = g_tx_buf;
        ip = fmt_str(ip, "INFO,SUB=");           ip = fmt_u32(ip, (uint32_t)FDIR_NUM_SUBSYS);
        ip = fmt_str(ip, ",CH=");                ip = fmt_u32(ip, (uint32_t)FDIR_TOTAL_CH);
        ip = fmt_str(ip, ",CTX=");               ip = fmt_u32(ip, (uint32_t)FDIR_CTX_DIM);
        ip = fmt_str(ip, ",STATE_B=");           ip = fmt_u32(ip, (uint32_t)sizeof(FDIR_SystemState_t));
        ip = fmt_str(ip, ",BOOT_AVG_CYC=");      ip = fmt_u32(ip, g_boot_avg_cycles);
        ip = fmt_str(ip, ",BOOT_AVG_US=");       ip = fmt_u32(ip, g_boot_avg_us);
        *ip++ = '\n'; *ip = '\0';
        fdir_uart_send_str(g_tx_buf);
      } else if (sync_byte == 0xAAU) {
        if (HAL_UART_Receive(&huart1, (uint8_t *)g_rx_frame, rx_bytes, 500U) == HAL_OK) {
          DWT_CYCCNT = 0U;
          FDIR_HealthState_t hst = FDIR_SystemStep(&g_fdir_sys_state, &g_fdir_sys_cfg,
                                                   &g_rx_frame[0], &g_rx_frame[FDIR_TOTAL_CH]);
          uint32_t cycles = DWT_CYCCNT;

          float max_s = 0.0f, max_p = 0.0f;
          for (uint16_t s = 0U; s < FDIR_NUM_SUBSYS; s++) {
            if (g_fdir_sys_state.score_max[s]  > max_s) { max_s = g_fdir_sys_state.score_max[s]; }
            if (g_fdir_sys_state.score_prog[s] > max_p) { max_p = g_fdir_sys_state.score_prog[s]; }
          }

          g_last_cycles         = cycles;
          g_last_us             = cycles / 72U;
          g_last_health_state   = (uint8_t)hst;
          g_last_max_milli      = fdir_to_milli(max_s);
          g_last_prog_milli     = fdir_to_milli(max_p);
          g_last_sys_prog_milli = fdir_to_milli(g_fdir_sys_state.score_sys_prog);
          g_last_root_sub       = g_fdir_sys_state.root_cause_sub;
          g_last_root_ch        = g_fdir_sys_state.root_cause_ch;
          g_total_steps++;
          if (hst == FDIR_HEALTH_WARNING)  { g_warn_count++; }
          if (hst == FDIR_HEALTH_CRITICAL) { g_crit_count++; }
          fdir_set_led(hst != FDIR_HEALTH_NOMINAL);

          char *rp = g_tx_buf;
          rp = fmt_str(rp, "RES,"); rp = fmt_u32(rp, g_total_steps);
          *rp++ = ',';              rp = fmt_u32(rp, (uint32_t)g_last_health_state);
          *rp++ = ',';              rp = fmt_i32(rp, g_last_max_milli);
          *rp++ = ',';              rp = fmt_i32(rp, g_last_prog_milli);
          *rp++ = ',';              rp = fmt_i32(rp, g_last_sys_prog_milli);
          *rp++ = ',';              rp = fmt_i32(rp, (int32_t)g_last_root_sub);
          *rp++ = ',';              rp = fmt_i32(rp, (int32_t)g_last_root_ch);
          *rp++ = ',';              rp = fmt_u32(rp, cycles);
          *rp++ = '\n'; *rp = '\0';
          fdir_uart_send_str(g_tx_buf);
        }
      }
    }
    /* USER CODE END WHILE */

    /* USER CODE BEGIN 3 */
  }
  /* USER CODE END 3 */
}

/**
  * @brief System Clock Configuration
  * @retval None
  */
void SystemClock_Config(void)
{
  RCC_OscInitTypeDef RCC_OscInitStruct = {0};
  RCC_ClkInitTypeDef RCC_ClkInitStruct = {0};

  /** Initializes the RCC Oscillators according to the specified parameters
  * in the RCC_OscInitTypeDef structure.
  */
  RCC_OscInitStruct.OscillatorType = RCC_OSCILLATORTYPE_HSE;
  RCC_OscInitStruct.HSEState = RCC_HSE_ON;
  RCC_OscInitStruct.HSEPredivValue = RCC_HSE_PREDIV_DIV1;
  RCC_OscInitStruct.HSIState = RCC_HSI_ON;
  RCC_OscInitStruct.PLL.PLLState = RCC_PLL_ON;
  RCC_OscInitStruct.PLL.PLLSource = RCC_PLLSOURCE_HSE;
  RCC_OscInitStruct.PLL.PLLMUL = RCC_PLL_MUL9;
  if (HAL_RCC_OscConfig(&RCC_OscInitStruct) != HAL_OK)
  {
    Error_Handler();
  }

  /** Initializes the CPU, AHB and APB buses clocks
  */
  RCC_ClkInitStruct.ClockType = RCC_CLOCKTYPE_HCLK|RCC_CLOCKTYPE_SYSCLK
                              |RCC_CLOCKTYPE_PCLK1|RCC_CLOCKTYPE_PCLK2;
  RCC_ClkInitStruct.SYSCLKSource = RCC_SYSCLKSOURCE_PLLCLK;
  RCC_ClkInitStruct.AHBCLKDivider = RCC_SYSCLK_DIV1;
  RCC_ClkInitStruct.APB1CLKDivider = RCC_HCLK_DIV2;
  RCC_ClkInitStruct.APB2CLKDivider = RCC_HCLK_DIV1;

  if (HAL_RCC_ClockConfig(&RCC_ClkInitStruct, FLASH_LATENCY_2) != HAL_OK)
  {
    Error_Handler();
  }
}

/* USER CODE BEGIN 4 */

/* USER CODE END 4 */

/**
  * @brief  This function is executed in case of error occurrence.
  * @retval None
  */
void Error_Handler(void)
{
  /* USER CODE BEGIN Error_Handler_Debug */
  /* User can add his own implementation to report the HAL error return state */
  __disable_irq();
  while (1)
  {
  }
  /* USER CODE END Error_Handler_Debug */
}
#ifdef USE_FULL_ASSERT
/**
  * @brief  Reports the name of the source file and the source line number
  *         where the assert_param error has occurred.
  * @param  file: pointer to the source file name
  * @param  line: assert_param error line source number
  * @retval None
  */
void assert_failed(uint8_t *file, uint32_t line)
{
  /* USER CODE BEGIN 6 */
  /* User can add his own implementation to report the file name and line number,
     ex: printf("Wrong parameters value: file %s on line %d\r\n", file, line) */
  /* USER CODE END 6 */
}
#endif /* USE_FULL_ASSERT */
