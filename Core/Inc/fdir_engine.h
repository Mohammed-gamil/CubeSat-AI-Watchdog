#ifndef FDIR_ENGINE_H
#define FDIR_ENGINE_H

#include <stdint.h>
#include <stdbool.h>

#define FDIR_NUM_SUBSYS       4U
#define FDIR_CH_PER_SUB       8U
#define FDIR_TOTAL_CH         32U
#define FDIR_CTX_DIM          10U

#define FDIR_WIN_LEN          32U
#define FDIR_STEM_RING_LEN    7U
#define FDIR_NUM_MODELS       2U
#define FDIR_STEM_FILTERS     24U
#define FDIR_BRANCH_FILTERS   12U
#define FDIR_FILM_HIDDEN      16U
#define FDIR_ENC_DIM          20U
#define FDIR_MAIN_OUT_DIM     16U   /* 8 values + 8 step-derivatives */

#define FDIR_HORIZON_SHORT    4U
#define FDIR_HORIZON_LONG     16U
#define FDIR_HORIZON_TREND    64U
#define FDIR_TREND_STRIDE     4U
#define FDIR_TREND_SLOTS      16U   /* 64s / 4s stride = 16 decimated slots */
#define FDIR_CHOL_PACKED      36U   /* 8x8 lower triangular: 8*9/2 */
#define FDIR_SPEC_LAG         8U
#define FDIR_SPEC_COMP        4U

/* Prognostics & Guard Constants (match fdir_ai/prognostics.py bit-for-bit) */
#define FDIR_SIG_CAL_FLOOR    0.28f
#define FDIR_CUSUM_K          1.35f
#define FDIR_CUSUM_DECAY      0.93f
#define FDIR_CUSUM_CAP        100.0f
#define FDIR_HUBER_CLIP       6.0f
#define FDIR_MEWMA_LAMBDA     0.04f
#define FDIR_FLATLINE_TICKS   20U
#define FDIR_FLATLINE_LATCH   20U
#define FDIR_PERSIST_WARN     6U
#define FDIR_PERSIST_CRIT     4U
#define FDIR_SYS_WARN_PERSIST 4U
#define FDIR_LINK_DROP_PERSIST 5U
#define FDIR_I2C_ERR_PERSIST  3U

typedef enum {
    FDIR_HEALTH_NOMINAL  = 0,
    FDIR_HEALTH_WARNING  = 1,
    FDIR_HEALTH_CRITICAL = 2
} FDIR_HealthState_t;

typedef struct {
    const int8_t *w;
    const float  *b;
    float         s;
} FDIR_QuantLayer_t;

typedef struct {
    /* Short-horizon model M_4 (H=4) */
    FDIR_QuantLayer_t m4_stem;
    FDIR_QuantLayer_t m4_film_fc1;
    FDIR_QuantLayer_t m4_film_fc2;
    FDIR_QuantLayer_t m4_bd1;
    FDIR_QuantLayer_t m4_bd3;
    FDIR_QuantLayer_t m4_enc;
    FDIR_QuantLayer_t m4_dec_main;

    /* Long-horizon model M_16 (H=16 + H=64 + Beta-NLL log_var) */
    FDIR_QuantLayer_t m16_stem;
    FDIR_QuantLayer_t m16_film_fc1;
    FDIR_QuantLayer_t m16_film_fc2;
    FDIR_QuantLayer_t m16_bd1;
    FDIR_QuantLayer_t m16_bd3;
    FDIR_QuantLayer_t m16_enc;
    FDIR_QuantLayer_t m16_dec_main;
    FDIR_QuantLayer_t m16_dec_h64;
    FDIR_QuantLayer_t m16_dec_logvar;
} FDIR_ModelWeights_t;

typedef struct {
    float   norm_med[FDIR_CH_PER_SUB];
    float   norm_scale[FDIR_CH_PER_SUB];
    float   mu_res[FDIR_CH_PER_SUB];
    float   sigma_cal[FDIR_CH_PER_SUB];
    float   chol_L_packed[FDIR_CHOL_PACKED];
    float   lim_lo[FDIR_CH_PER_SUB];
    float   lim_hi[FDIR_CH_PER_SUB];
    uint8_t dyn_mask;          /* Bit c: continuous physical channel */
    uint8_t active_dyn_mask;   /* Bit c: continuous channel active on commissioning */
    float   tau_max_warn;
    float   tau_max_crit;
    float   tau_comp_warn;
    float   tau_comp_crit;
    float   tau_mewma_warn;
    float   tau_cusum_warn;
    float   tau_cusum_crit;
    float   tau_h64_warn;
    int8_t  spec_V_q[FDIR_SPEC_LAG * FDIR_SPEC_COMP];
    float   spec_V_s;
    float   tau_spec_warn;
} FDIR_SubsysCalib_t;

typedef struct {
    FDIR_ModelWeights_t weights;
    FDIR_SubsysCalib_t  sub[FDIR_NUM_SUBSYS];
    float               tau_sys_prog_warn;
    float               tau_sys_prog_crit;
} FDIR_SystemConfig_t;

typedef struct {
    /* Causal Incremental TCN Caches (8-tick input ring shared w/ Spectral Guard) & Q11 Ring Buffers */
    int16_t  win_q11[FDIR_NUM_SUBSYS][FDIR_SPEC_LAG][FDIR_CH_PER_SUB];
    int16_t  stem_ring[FDIR_NUM_SUBSYS][FDIR_NUM_MODELS][FDIR_STEM_RING_LEN][FDIR_STEM_FILTERS];
    uint8_t  mcat_ring[FDIR_NUM_SUBSYS][FDIR_NUM_MODELS][FDIR_WIN_LEN][FDIR_BRANCH_FILTERS * 2U];
    uint16_t mcat_sum[FDIR_NUM_SUBSYS][FDIR_NUM_MODELS][FDIR_BRANCH_FILTERS * 2U];

    int16_t pred_h4_q11[FDIR_NUM_SUBSYS][FDIR_HORIZON_SHORT][FDIR_MAIN_OUT_DIM];
    int16_t pred_h16_q11[FDIR_NUM_SUBSYS][FDIR_HORIZON_LONG][FDIR_MAIN_OUT_DIM];
    int16_t pred_h64_q11[FDIR_NUM_SUBSYS][FDIR_TREND_SLOTS][FDIR_CH_PER_SUB];
    uint8_t logvar_u8[FDIR_NUM_SUBSYS][FDIR_HORIZON_LONG][FDIR_CH_PER_SUB];

    /* Sequential Step Derivatives, Guards & Prognostics States */
    float   prev_z[FDIR_NUM_SUBSYS][FDIR_CH_PER_SUB];
    float   prev_raw[FDIR_NUM_SUBSYS][FDIR_CH_PER_SUB];
    float   cusum_p[FDIR_NUM_SUBSYS][FDIR_CH_PER_SUB];
    float   cusum_m[FDIR_NUM_SUBSYS][FDIR_CH_PER_SUB];
    float   mewma_z[FDIR_NUM_SUBSYS][FDIR_CH_PER_SUB];

    uint8_t freeze_run[FDIR_NUM_SUBSYS][FDIR_CH_PER_SUB];
    uint8_t flatline_latch[FDIR_NUM_SUBSYS];
    uint8_t warn_persist[FDIR_NUM_SUBSYS];
    uint8_t crit_persist[FDIR_NUM_SUBSYS];
    uint8_t link_drop_run;
    uint8_t i2c_err_run;
    uint8_t sys_warn_persist;

    int32_t  first_onset_t[FDIR_NUM_SUBSYS];
    uint32_t sample_count;

    /* Live Diagnostic Telemetry Outputs */
    FDIR_HealthState_t state_sys;
    FDIR_HealthState_t state_sub[FDIR_NUM_SUBSYS];
    uint8_t            guard_flags[FDIR_NUM_SUBSYS];
    float              score_max[FDIR_NUM_SUBSYS];
    float              score_comp[FDIR_NUM_SUBSYS];
    float              score_mewma[FDIR_NUM_SUBSYS];
    float              score_cusum[FDIR_NUM_SUBSYS];
    float              score_h64[FDIR_NUM_SUBSYS];
    float              score_prog[FDIR_NUM_SUBSYS];
    float              score_sys_prog;
    int8_t             root_cause_sub;
    int8_t             root_cause_ch;
} FDIR_SystemState_t;

void FDIR_SystemInit(FDIR_SystemState_t *st);

FDIR_HealthState_t FDIR_SystemStep(FDIR_SystemState_t *st,
                                   const FDIR_SystemConfig_t *cfg,
                                   const float raw_32[FDIR_TOTAL_CH],
                                   const float c_orb[FDIR_CTX_DIM]);

#endif /* FDIR_ENGINE_H */
