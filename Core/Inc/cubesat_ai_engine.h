#ifndef CUBESAT_AI_ENGINE_H
#define CUBESAT_AI_ENGINE_H

#include <stdint.h>
#include "weights.h"

// حالات نظام الـ FDIR الفضائي
#define FDIR_NOMINAL          0U
#define FDIR_FAULT_CONFIRMED  1U
#define FDIR_MEM_CORRUPT      2U

// إعدادات مرشح الاستمرارية (Asymmetric Persistence Filter)
#define FDIR_TRIP_COUNT       2U  // نافذتين متتاليتين لتأكيد العطل (يصطاد الهجوم أسرع)
#define FDIR_CLEAR_COUNT      1U  // يخرج من حالة الطوارئ فوراً أول ما القراءات ترجع سليمة!
// مصفوفات الـ SRAM مع حراس ذاكرة (Memory Canaries) ضد الـ Buffer Overflow
static uint32_t canary_pre = 0xDEADBEEFU;
static int8_t buf_ping[8 * 52] __attribute__((aligned(4))); // 416 B
static int8_t buf_pong[8 * 8]  __attribute__((aligned(4))); // 64 B
static uint32_t canary_post = 0xCAFEBABEU;

// متغيرات حالة الـ FDIR المستمرة عبر الزمن
typedef struct {
    uint8_t  state;
    uint8_t  fault_streak;
    uint8_t  clear_streak;
    uint32_t expected_weights_crc;
    uint8_t  crc_initialized;
} CubeSat_FDIR_Context_t;

static CubeSat_FDIR_Context_t fdir_ctx = {FDIR_NOMINAL, 0U, 0U, 0U, 0U};

// ==============================================================================
// 1. SEU Radiation Integrity Guard (CRC-32 on Flash Weights + SRAM Canaries)
// ==============================================================================
static uint32_t crc32_compute_words(const uint32_t *data, uint32_t word_count, uint32_t crc) {
    for (uint32_t i = 0; i < word_count; i++) {
        crc ^= data[i];
        for (int b = 0; b < 32; b++) {
            crc = (crc >> 1) ^ (0xEDB88320U & (-(int32_t)(crc & 1U)));
        }
    }
    return crc;
}

static uint32_t cubesat_compute_weights_crc(void) {
    uint32_t crc = 0xFFFFFFFFU;
    crc = crc32_compute_words(dw1_w_packed, sizeof(dw1_w_packed) / 4U, crc);
    crc = crc32_compute_words(pw1_w_packed, sizeof(pw1_w_packed) / 4U, crc);
    crc = crc32_compute_words(dw2_w_packed, sizeof(dw2_w_packed) / 4U, crc);
    crc = crc32_compute_words(pw2_w_packed, sizeof(pw2_w_packed) / 4U, crc);
    crc = crc32_compute_words(fc_w_packed,  sizeof(fc_w_packed)  / 4U, crc);
    return ~crc;
}

static inline void cubesat_fdir_reset(void) {
    fdir_ctx.state        = FDIR_NOMINAL;
    fdir_ctx.fault_streak = 0U;
    fdir_ctx.clear_streak = 0U;
    fdir_ctx.expected_weights_crc = cubesat_compute_weights_crc();
    fdir_ctx.crc_initialized = 1U;
}

static inline int8_t clamp_relu_int8(int32_t val) {
    if (val <= 0)   return 0;
    if (val >= 127) return 127;
    return (int8_t)val;
}

static inline int32_t mac4_m3(uint32_t x, uint32_t w) {
    int32_t s;
    s  = (int32_t)(int8_t)(x)       * (int32_t)(int8_t)(w);
    s += (int32_t)(int8_t)(x >> 8)  * (int32_t)(int8_t)(w >> 8);
    s += (int32_t)(int8_t)(x >> 16) * (int32_t)(int8_t)(w >> 16);
    s += (int32_t)(int8_t)(x >> 24) * (int32_t)(int8_t)(w >> 24);
    return s;
}

// ==============================================================================
// 2. Tier-1 Instantaneous Stuck-At / Freeze Guard (4 Consecutive Identical Steps)
// ==============================================================================
static inline uint8_t cubesat_tier1_freeze_guard(const int8_t input_window[16][52]) {
    for (int g = 4; g < 36; g += 4) {
        uint8_t consec_frozen = 0;
        for (int t = 1; t < 16; t++) {
            uint32_t curr = *(const uint32_t *)&input_window[t][g];
            uint32_t prev = *(const uint32_t *)&input_window[t - 1][g];
            if (curr == prev) {
                consec_frozen++;
                if (consec_frozen >= 4U) {
                    return 1U; // تجميد مؤكد للحساسات!
                }
            } else {
                consec_frozen = 0U;
            }
        }
    }
    return 0U;
}

// ==============================================================================
// 3. Tier-2 Bare-Metal Dilated 1D-CNN Inference
// ==============================================================================
int32_t cubesat_cnn_infer(const int8_t input_window[16][52]) {
    const int32_t r1 = (DW1_SHIFT > 0) ? (1 << (DW1_SHIFT - 1)) : 0;
    const int8_t *w1 = (const int8_t *)dw1_w_packed;

    for (int t_out = 0; t_out < 8; t_out++) {
        int tb = t_out << 1;
        int8_t *out = &buf_ping[t_out * 52];
        const int8_t *in0 = (t_out > 0) ? input_window[tb - 1] : 0;
        const int8_t *in1 = input_window[tb];
        const int8_t *in2 = input_window[tb + 1];

        for (int c = 0; c < 52; c++) {
            int32_t acc = dw1_bias[c];
            if (in0) acc += (int32_t)in0[c] * (int32_t)w1[c];
            acc += (int32_t)in1[c] * (int32_t)w1[52 + c];
            acc += (int32_t)in2[c] * (int32_t)w1[104 + c];
            out[c] = clamp_relu_int8((acc + r1) >> DW1_SHIFT);
        }
    }

    const int32_t r2 = (PW1_SHIFT > 0) ? (1 << (PW1_SHIFT - 1)) : 0;
    for (int t = 0; t < 8; t++) {
        const uint32_t *x = (const uint32_t *)&buf_ping[t * 52];
        int8_t *out = &buf_pong[t * 8];
        for (int oc = 0; oc < 8; oc++) {
            const uint32_t *w = &pw1_w_packed[oc * 13];
            int32_t acc = pw1_bias[oc];
            acc += mac4_m3(x[0], w[0])  + mac4_m3(x[1], w[1])  + mac4_m3(x[2], w[2])  + mac4_m3(x[3], w[3]);
            acc += mac4_m3(x[4], w[4])  + mac4_m3(x[5], w[5])  + mac4_m3(x[6], w[6])  + mac4_m3(x[7], w[7]);
            acc += mac4_m3(x[8], w[8])  + mac4_m3(x[9], w[9])  + mac4_m3(x[10], w[10]) + mac4_m3(x[11], w[11]);
            acc += mac4_m3(x[12], w[12]);
            out[oc] = clamp_relu_int8((acc + r2) >> PW1_SHIFT);
        }
    }

    const int32_t r3 = (DW2_SHIFT > 0) ? (1 << (DW2_SHIFT - 1)) : 0;
    const int8_t *w3 = (const int8_t *)dw2_w_packed;
    for (int t_out = 0; t_out < 4; t_out++) {
        int tb = t_out << 1;
        const int8_t *in0 = (t_out >= 1) ? &buf_pong[(tb - 2) * 8] : 0;
        const int8_t *in1 = &buf_pong[tb * 8];
        const int8_t *in2 = (t_out <= 2) ? &buf_pong[(tb + 2) * 8] : 0;
        int8_t *out = &buf_ping[t_out * 8];

        for (int c = 0; c < 8; c++) {
            int32_t acc = dw2_bias[c];
            if (in0) acc += (int32_t)in0[c] * (int32_t)w3[c];
            acc += (int32_t)in1[c] * (int32_t)w3[8 + c];
            if (in2) acc += (int32_t)in2[c] * (int32_t)w3[16 + c];
            out[c] = clamp_relu_int8((acc + r3) >> DW2_SHIFT);
        }
    }

    const int32_t r4 = (PW2_SHIFT > 0) ? (1 << (PW2_SHIFT - 1)) : 0;
    for (int t = 0; t < 4; t++) {
        const uint32_t *x = (const uint32_t *)&buf_ping[t * 8];
        int8_t *out = &buf_pong[t * 8];
        for (int oc = 0; oc < 8; oc++) {
            const uint32_t *w = &pw2_w_packed[oc * 2];
            int32_t acc = pw2_bias[oc] + mac4_m3(x[0], w[0]) + mac4_m3(x[1], w[1]);
            out[oc] = clamp_relu_int8((acc + r4) >> PW2_SHIFT);
        }
    }

    int32_t final_acc = fc_bias[0];
    const int8_t *w5 = (const int8_t *)fc_w_packed;
    for (int c = 0; c < 8; c++) {
        int32_t gap = ((int32_t)buf_pong[c] + (int32_t)buf_pong[8 + c] +
                       (int32_t)buf_pong[16 + c] + (int32_t)buf_pong[24 + c] + 2) >> 2;
        final_acc += gap * (int32_t)w5[c];
    }
    return final_acc;
}

// ==============================================================================
// 4. Space-Grade 3-Tier FDIR Step (SEU Check + Tier1 + Tier2 + Tier3 Persistence)
// ==============================================================================
static inline uint8_t cubesat_space_grade_fdir_step(const int8_t input_window[16][52],
                                                    int32_t *out_logit,
                                                    uint8_t *out_raw_detect) {
    if (!fdir_ctx.crc_initialized) {
        cubesat_fdir_reset();
    }

    // فحص سلامة الذاكرة ضد الإشعاع (SEU) والـ Buffer Overflow
    if (canary_pre != 0xDEADBEEFU || canary_post != 0xCAFEBABEU ||
        cubesat_compute_weights_crc() != fdir_ctx.expected_weights_crc) {
        fdir_ctx.state = FDIR_MEM_CORRUPT;
        if (out_logit) *out_logit = 0;
        if (out_raw_detect) *out_raw_detect = 1U;
        return FDIR_MEM_CORRUPT;
    }

    int32_t logit = cubesat_cnn_infer(input_window);
    if (out_logit) *out_logit = logit;

    uint8_t raw_flag = (logit > ANOMALY_THRESHOLD_INT32) ? 1U : cubesat_tier1_freeze_guard(input_window);
    if (out_raw_detect) *out_raw_detect = raw_flag;

    // Tier-3 Asymmetric Hysteresis & Persistence Filter
    if (raw_flag) {
        fdir_ctx.fault_streak++;
        fdir_ctx.clear_streak = 0U;
        if (fdir_ctx.fault_streak >= FDIR_TRIP_COUNT) {
            fdir_ctx.state = FDIR_FAULT_CONFIRMED;
        }
    } else {
        fdir_ctx.clear_streak++;
        fdir_ctx.fault_streak = 0U;
        if (fdir_ctx.clear_streak >= FDIR_CLEAR_COUNT) {
            fdir_ctx.state = FDIR_NOMINAL;
        }
    }

    return fdir_ctx.state;
}

#endif // CUBESAT_AI_ENGINE_H
