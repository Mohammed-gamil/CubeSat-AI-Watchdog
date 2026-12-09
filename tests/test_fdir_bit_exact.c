#if !defined(USE_HAL_DRIVER) && !defined(STM32F103xB)

#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#include "fdir_engine.h"
#include "fdir_weights.h"
#include "fdir_bit_exact_vectors.h"

static float f_abs(float x) {
    return (x < 0.0f) ? -x : x;
}

int main(void) {
    FDIR_RuntimeState_t st;
    FDIR_Init(&st);

    float max_diff_neural  = 0.0f;
    float max_diff_det     = 0.0f;
    float max_diff_unified = 0.0f;
    float max_diff_ew4     = 0.0f;
    float max_diff_ew16    = 0.0f;

    unsigned int alarm_mismatches   = 0U;
    unsigned int fault_mismatches   = 0U;
    unsigned int action_mismatches  = 0U;
    unsigned int channel_mismatches = 0U;

    unsigned int fault_hist[6] = {0U};

    for (unsigned int t = 0U; t < TEST_NUM_SAMPLES; t++) {
        bool alarm = FDIR_Step(&st, &g_fdir_model_cfg, test_samples[t]);

        float d_neural  = f_abs(st.neural_score  - exp_neural_score[t]);
        float d_det     = f_abs(st.det_score     - exp_det_score[t]);
        float d_unified = f_abs(st.unified_score - exp_unified_score[t]);
        float d_ew4     = f_abs(st.ewma_h4       - exp_ewma_h4[t]);
        float d_ew16    = f_abs(st.ewma_h16      - exp_ewma_h16[t]);

        if (d_neural  > max_diff_neural)  max_diff_neural  = d_neural;
        if (d_det     > max_diff_det)     max_diff_det     = d_det;
        if (d_unified > max_diff_unified) max_diff_unified = d_unified;
        if (d_ew4     > max_diff_ew4)     max_diff_ew4     = d_ew4;
        if (d_ew16    > max_diff_ew16)    max_diff_ew16    = d_ew16;

        uint8_t got_alarm  = alarm ? 1U : 0U;
        uint8_t got_fault  = (uint8_t)st.fault_type;
        uint8_t got_action = (uint8_t)st.recovery_action;
        uint16_t got_ch    = st.primary_fault_channel;

        if (got_alarm  != exp_alarm[t])           alarm_mismatches++;
        if (got_fault  != exp_fault_type[t])      fault_mismatches++;
        if (got_action != exp_recovery_action[t]) action_mismatches++;
        if (got_ch     != exp_primary_ch[t])      channel_mismatches++;

        if (got_fault < 6U) {
            fault_hist[got_fault]++;
        }

        if (d_unified >= 1e-3f || got_alarm != exp_alarm[t] || got_fault != exp_fault_type[t]) {
            printf("DIVERGE t=%u: C(uni=%.6f, det=%.6f, neu=%.6f, flt=%u) vs PY(uni=%.6f, det=%.6f, neu=%.6f, flt=%u)\n",
                   t,
                   (double)st.unified_score, (double)st.det_score, (double)st.neural_score, (unsigned int)got_fault,
                   (double)exp_unified_score[t], (double)exp_det_score[t], (double)exp_neural_score[t], (unsigned int)exp_fault_type[t]);
        }
    }

    float overall_max_diff = max_diff_neural;
    if (max_diff_det     > overall_max_diff) overall_max_diff = max_diff_det;
    if (max_diff_unified > overall_max_diff) overall_max_diff = max_diff_unified;
    if (max_diff_ew4     > overall_max_diff) overall_max_diff = max_diff_ew4;
    if (max_diff_ew16    > overall_max_diff) overall_max_diff = max_diff_ew16;

    unsigned int state_mismatches = alarm_mismatches + fault_mismatches + action_mismatches + channel_mismatches;

    size_t sram_instance_bytes = sizeof(FDIR_RuntimeState_t);
    size_t sram_scratch_bytes  = (size_t)(FDIR_MAX_CHANNELS * (FDIR_WIN_LEN + 2U) * sizeof(int16_t))
                               + (size_t)(FDIR_STEM_FILTERS * FDIR_WIN_LEN * sizeof(int32_t))
                               + (size_t)(FDIR_STEM_FILTERS * (FDIR_WIN_LEN + 6U) * sizeof(int16_t))
                               + (size_t)(FDIR_WIN_LEN * sizeof(int32_t))
                               + (size_t)(48U * sizeof(float));
    size_t flash_arrays_bytes  = sizeof(fdir_stem_w_h4) + sizeof(fdir_stem_b_h4)
                               + sizeof(fdir_bd1_w_h4)  + sizeof(fdir_bd1_b_h4)
                               + sizeof(fdir_bd3_w_h4)  + sizeof(fdir_bd3_b_h4)
                               + sizeof(fdir_enc_w_h4)  + sizeof(fdir_enc_b_h4)
                               + sizeof(fdir_dec_w_h4)  + sizeof(fdir_dec_b_h4)
                               + sizeof(fdir_stem_w_h16) + sizeof(fdir_stem_b_h16)
                               + sizeof(fdir_bd1_w_h16)  + sizeof(fdir_bd1_b_h16)
                               + sizeof(fdir_bd3_w_h16)  + sizeof(fdir_bd3_b_h16)
                               + sizeof(fdir_enc_w_h16)  + sizeof(fdir_enc_b_h16)
                               + sizeof(fdir_dec_w_h16)  + sizeof(fdir_dec_b_h16)
                               + sizeof(fdir_norm_mu) + sizeof(fdir_norm_sd);
    size_t flash_total_bytes   = flash_arrays_bytes + sizeof(FDIR_ModelConfig_t);

    printf("=== Neuro-Symbolic FDIR Bit-Exact C Verification ===\n");
    printf("Steps verified       : %u\n", (unsigned int)TEST_NUM_SAMPLES);
    printf("max_abs_diff neural  : %.9e\n", (double)max_diff_neural);
    printf("max_abs_diff det     : %.9e\n", (double)max_diff_det);
    printf("max_abs_diff unified : %.9e\n", (double)max_diff_unified);
    printf("max_abs_diff ewma_h4 : %.9e\n", (double)max_diff_ew4);
    printf("max_abs_diff ewma_h16: %.9e\n", (double)max_diff_ew16);
    printf("OVERALL max_abs_diff : %.9e\n", (double)overall_max_diff);
    printf("Mismatches (alm/flt/act/ch): %u / %u / %u / %u\n",
           alarm_mismatches, fault_mismatches, action_mismatches, channel_mismatches);
    printf("Fault counts (NOM=%u, FLAT=%u, CMD=%u, ENV=%u, DRIFT=%u)\n",
           fault_hist[0], fault_hist[2], fault_hist[3], fault_hist[4], fault_hist[5]);
    printf("SRAM footprint (C=%u): instance=%zu B, shared_scratch=%zu B, 1-subsys=%zu B, 4-subsys=%zu B\n",
           (unsigned int)FDIR_MAX_CHANNELS,
           sram_instance_bytes,
           sram_scratch_bytes,
           sram_instance_bytes + sram_scratch_bytes,
           4U * sram_instance_bytes + sram_scratch_bytes);
    printf("Flash footprint (C=%u): arrays=%zu B, cfg_struct=%zu B, total=%zu B (%.2f KB)\n",
           (unsigned int)g_fdir_model_cfg.num_channels,
           flash_arrays_bytes,
           sizeof(FDIR_ModelConfig_t),
           flash_total_bytes,
           (double)flash_total_bytes / 1024.0);

    if (overall_max_diff < 1e-3f && state_mismatches == 0U) {
        printf("RESULT: PASS (Fixed-Point Parity < 1e-3)\n");
        return 0;
    }

    printf("RESULT: FAIL\n");
    return 1;
}

#else
typedef int fdir_host_test_only_t;
#endif
