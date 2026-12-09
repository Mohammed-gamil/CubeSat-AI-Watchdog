#include "fdir_engine.h"
#include <string.h>

static inline float relu_f(float x) { return (x > 0.0f) ? x : 0.0f; }
static inline float abs_f(float x)  {
    uint32_t u = 0U;
    memcpy(&u, &x, sizeof(u));
    u &= 0x7FFFFFFFU;
    memcpy(&x, &u, sizeof(x));
    return x;
}
static __attribute__((noinline)) float max_f(float a, float b) { return (a > b) ? a : b; }
static __attribute__((noinline)) float clamp_f(float x, float lo, float hi) {
    return (x < lo) ? lo : ((x > hi) ? hi : x);
}

static inline bool fast_isfinite(float x) {
    uint32_t u = 0U;
    memcpy(&u, &x, sizeof(u));
    return (u & 0x7F800000U) != 0x7F800000U;
}

static __attribute__((noinline)) float fast_sqrtf(float x) {
    if (x <= 0.0f) { return 0.0f; }
    uint32_t u = 0U;
    memcpy(&u, &x, sizeof(u));
    u = 0x5F375A86U - (u >> 1);
    float y = 0.0f;
    memcpy(&y, &u, sizeof(y));
    const float half_x = 0.5f * x;
    y = y * (1.5f - half_x * y * y);
    y = y * (1.5f - half_x * y * y);
    y = y * (1.5f - half_x * y * y);
    return x * y;
}

static inline float fast_tanhf(float x) {
    if (x >= 4.97f) { return 1.0f; }
    if (x <= -4.97f) { return -1.0f; }
    float x2 = x * x;
    float num = x * (135135.0f + x2 * (17325.0f + x2 * (378.0f + x2)));
    float den = 135135.0f + x2 * (62370.0f + x2 * (3150.0f + 28.0f * x2));
    return num / den;
}

static inline float fast_expf(float x) {
    if (x > 20.0f) { x = 20.0f; }
    if (x < -20.0f) { x = -20.0f; }
    float kf = x * 1.44269504f;
    int32_t k = (kf >= 0.0f) ? (int32_t)(kf + 0.5f) : (int32_t)(kf - 0.5f);
    float r = x - (float)k * 0.69314718f;
    float p = 1.0f + r * (1.0f + r * (0.5f + r * (0.16666667f + r * 0.04166667f)));
    uint32_t pow2k = (uint32_t)(k + 127) << 23;
    float scale = 0.0f;
    memcpy(&scale, &pow2k, sizeof(scale));
    return p * scale;
}

static __attribute__((noinline)) int16_t pack_q(float x, float scale) {
    float s = x * scale;
    if (s >= 32767.0f) { return 32767; }
    if (s <= -32767.0f) { return -32767; }
    return (s >= 0.0f) ? (int16_t)(s + 0.5f) : (int16_t)(s - 0.5f);
}

static inline int16_t pack_q11(float x) { return pack_q(x, 2048.0f); }
static inline int16_t pack_q10(float x) { return pack_q(x, 1024.0f); }

static __attribute__((noinline)) float unpack_q11(int16_t q) {
    return (float)q * (1.0f / 2048.0f);
}

static inline uint8_t pack_u8_q3(float x) {
    float s = x * 8.0f;
    if (s <= 0.0f) { return 0U; }
    if (s >= 255.0f) { return 255U; }
    return (uint8_t)(s + 0.5f);
}

static inline uint8_t pack_logvar_u8(float lv) {
    float s = (lv + 2.4f) * (255.0f / 5.6f);
    if (s <= 0.0f) { return 0U; }
    if (s >= 255.0f) { return 255U; }
    return (uint8_t)(s + 0.5f);
}

static inline float unpack_logvar_u8(uint8_t u) {
    return ((float)u * (5.6f / 255.0f)) - 2.4f;
}

static __attribute__((noinline)) void quantize_vec_q(const float *in_f, int16_t *out_q, uint16_t n, float scale) {
    for (uint16_t i = 0U; i < n; i++) {
        out_q[i] = pack_q(in_f[i], scale);
    }
}

static __attribute__((noinline)) void unpack_q11_vec(const int16_t *in_q, float *out_f, uint16_t n) {
    for (uint16_t i = 0U; i < n; i++) {
        out_f[i] = unpack_q11(in_q[i]);
    }
}

static __attribute__((noinline)) float update_cusum_val(float cur, float inc) {
    if (inc > 0.0f) {
        return clamp_f(cur + inc, 0.0f, FDIR_CUSUM_CAP);
    }
    return max_f(0.0f, cur * FDIR_CUSUM_DECAY + inc);
}

static __attribute__((noinline)) uint8_t leaky_inc_u8(uint8_t cur, bool cond, uint8_t cap) {
    if (cond) {
        return (cur < cap) ? (uint8_t)(cur + 1U) : cap;
    }
    return (cur > 0U) ? (uint8_t)(cur - 1U) : 0U;
}

static __attribute__((noinline)) float compute_spectral_err_sub(
    const FDIR_SystemState_t *st,
    uint16_t s,
    uint32_t t_curr,
    const FDIR_SubsysCalib_t *cal)
{
    if (t_curr + 1U < FDIR_SPEC_LAG) {
        return 0.0f;
    }
    float best_err = 0.0f;
    const float vs = cal->spec_V_s;
    for (uint16_t c = 0U; c < FDIR_CH_PER_SUB; c++) {
        bool is_dyn = ((cal->active_dyn_mask >> c) & 1U) != 0U;
        if (s == 1U && c >= 6U) { is_dyn = false; }
        if (!is_dyn) { continue; }

        float v[FDIR_SPEC_LAG];
        float sum = 0.0f;
        for (uint16_t r = 0U; r < FDIR_SPEC_LAG; r++) {
            float vr = unpack_q11(st->win_q11[s][(t_curr + 1U + r) & (FDIR_SPEC_LAG - 1U)][c]);
            v[r] = vr;
            sum += vr;
        }
        float mean = sum * (1.0f / (float)FDIR_SPEC_LAG);
        for (uint16_t r = 0U; r < FDIR_SPEC_LAG; r++) {
            v[r] -= mean;
        }
        float pk[FDIR_SPEC_COMP];
        for (uint16_t k = 0U; k < FDIR_SPEC_COMP; k++) {
            float dot = 0.0f;
            for (uint16_t r = 0U; r < FDIR_SPEC_LAG; r++) {
                dot += v[r] * (float)cal->spec_V_q[r * FDIR_SPEC_COMP + k];
            }
            pk[k] = dot * vs;
        }
        float sq_err = 0.0f;
        for (uint16_t r = 0U; r < FDIR_SPEC_LAG; r++) {
            float rec = 0.0f;
            for (uint16_t k = 0U; k < FDIR_SPEC_COMP; k++) {
                rec += pk[k] * (float)cal->spec_V_q[r * FDIR_SPEC_COMP + k];
            }
            float d = v[r] - rec * vs;
            sq_err += d * d;
        }
        best_err = max_f(best_err, fast_sqrtf(sq_err));
    }
    return best_err;
}

static __attribute__((noinline)) void run_linear_q10_int8(const int16_t *in_q10, uint16_t in_dim,
                                                          const FDIR_QuantLayer_t *layer,
                                                          float *out_vec, uint16_t out_dim, bool apply_relu)
{
    const float eff_scale = layer->s * (1.0f / 1024.0f);
    for (uint16_t i = 0U; i < out_dim; i++) {
        int32_t acc = 0;
        const int8_t *w_row = &layer->w[(uint32_t)i * in_dim];
        for (uint16_t j = 0U; j < in_dim; j++) {
            acc += (int32_t)in_q10[j] * (int32_t)w_row[j];
        }
        float v = (float)acc * eff_scale + layer->b[i];
        out_vec[i] = apply_relu ? relu_f(v) : v;
    }
}

static void run_dilated_branch_step(FDIR_SystemState_t *st, uint16_t s, uint16_t m_idx,
                                    uint16_t mcat_slot, uint16_t ch_offset,
                                    const int16_t *s0, const int16_t *s1, const int16_t *s2,
                                    const FDIR_QuantLayer_t *layer,
                                    float *feat_mean, float *feat_last)
{
    const float sc = layer->s * (1.0f / 1024.0f);
    for (uint16_t f = 0U; f < FDIR_BRANCH_FILTERS; f++) {
        int32_t acc = 0;
        const int8_t *wp = &layer->w[(uint32_t)f * (FDIR_STEM_FILTERS * 3U)];
        for (uint16_t c = 0U; c < FDIR_STEM_FILTERS; c++, wp += 3U) {
            acc += (int32_t)s0[c] * (int32_t)wp[0]
                 + (int32_t)s1[c] * (int32_t)wp[1]
                 + (int32_t)s2[c] * (int32_t)wp[2];
        }
        float val = relu_f((float)acc * sc + layer->b[f]);
        uint16_t ch = ch_offset + f;
        uint8_t u8 = pack_u8_q3(val);
        uint16_t prev_u8 = (uint16_t)st->mcat_ring[s][m_idx][mcat_slot][ch];
        uint16_t new_sum = (uint16_t)(st->mcat_sum[s][m_idx][ch] + (uint16_t)u8 - prev_u8);
        st->mcat_sum[s][m_idx][ch] = new_sum;
        st->mcat_ring[s][m_idx][mcat_slot][ch] = u8;

        feat_mean[f] = (float)new_sum * (1.0f / 256.0f); /* 32 * 8 = 256 */
        feat_last[f] = val;
    }
}

static __attribute__((noinline)) void run_orbit_film_tcn_step(
    FDIR_SystemState_t *st,
    const FDIR_ModelWeights_t *w,
    uint16_t s,
    uint16_t m_idx,
    uint32_t t_curr,
    const int16_t c_orb_q10[FDIR_CTX_DIM],
    bool run_heads,
    float out_main[FDIR_MAIN_OUT_DIM],
    float *out_h64,
    float *out_lv)
{
    const FDIR_QuantLayer_t *stem     = (m_idx == 0U) ? &w->m4_stem     : &w->m16_stem;
    const FDIR_QuantLayer_t *film_fc1 = (m_idx == 0U) ? &w->m4_film_fc1 : &w->m16_film_fc1;
    const FDIR_QuantLayer_t *film_fc2 = (m_idx == 0U) ? &w->m4_film_fc2 : &w->m16_film_fc2;
    const FDIR_QuantLayer_t *bd1      = (m_idx == 0U) ? &w->m4_bd1      : &w->m16_bd1;
    const FDIR_QuantLayer_t *bd3      = (m_idx == 0U) ? &w->m4_bd3      : &w->m16_bd3;
    const FDIR_QuantLayer_t *enc      = (m_idx == 0U) ? &w->m4_enc      : &w->m16_enc;
    const FDIR_QuantLayer_t *dec_main = (m_idx == 0U) ? &w->m4_dec_main : &w->m16_dec_main;

    float film_h[FDIR_FILM_HIDDEN];
    int16_t film_h_q10[FDIR_FILM_HIDDEN];
    float film_out[FDIR_STEM_FILTERS * 2U];

    /* 1. Compute OrbitFiLM affine modulation parameters */
    run_linear_q10_int8(c_orb_q10, FDIR_CTX_DIM, film_fc1, film_h, FDIR_FILM_HIDDEN, true);
    quantize_vec_q(film_h, film_h_q10, FDIR_FILM_HIDDEN, 1024.0f);
    run_linear_q10_int8(film_h_q10, FDIR_FILM_HIDDEN, film_fc2, film_out, FDIR_STEM_FILTERS * 2U, false);

    /* 2. Single-Tick Causal Stem Conv1d(8 -> 24, k=3) + In-Place FiLM -> Q10 stem_ring */
    const int16_t *x0 = st->win_q11[s][(t_curr + 6U) & (FDIR_SPEC_LAG - 1U)];
    const int16_t *x1 = st->win_q11[s][(t_curr + 7U) & (FDIR_SPEC_LAG - 1U)];
    const int16_t *x2 = st->win_q11[s][t_curr & (FDIR_SPEC_LAG - 1U)];
    const uint32_t stem_slot = t_curr % FDIR_STEM_RING_LEN;
    int16_t *stem_dst = st->stem_ring[s][m_idx][stem_slot];
    const float sc_stem = stem->s * (1.0f / 2048.0f);

    for (uint16_t f = 0U; f < FDIR_STEM_FILTERS; f++) {
        int32_t acc = 0;
        const int8_t *wp = &stem->w[(uint32_t)f * (FDIR_CH_PER_SUB * 3U)];
        for (uint16_t c = 0U; c < FDIR_CH_PER_SUB; c++, wp += 3U) {
            acc += (int32_t)x0[c] * (int32_t)wp[0]
                 + (int32_t)x1[c] * (int32_t)wp[1]
                 + (int32_t)x2[c] * (int32_t)wp[2];
        }
        float gamma = 1.0f + clamp_f(film_out[f], -0.75f, 0.75f);
        float beta  = clamp_f(film_out[f + FDIR_STEM_FILTERS], -2.5f, 2.5f);
        float hr = relu_f((float)acc * sc_stem + stem->b[f]);
        stem_dst[f] = pack_q10(gamma * hr + beta);
    }

    /* 3 & 4. Single-Tick Dilated Branches (d=1 & d=3) + O(1) Sliding Mean Pool */
    float feat[FDIR_BRANCH_FILTERS * 4U];
    const uint16_t mcat_slot = (uint16_t)(t_curr & (FDIR_WIN_LEN - 1U));
    const int16_t *d1_0 = st->stem_ring[s][m_idx][(t_curr + 5U) % FDIR_STEM_RING_LEN];
    const int16_t *d1_1 = st->stem_ring[s][m_idx][(t_curr + 6U) % FDIR_STEM_RING_LEN];
    const int16_t *d3_0 = st->stem_ring[s][m_idx][(t_curr + 1U) % FDIR_STEM_RING_LEN];
    const int16_t *d3_1 = st->stem_ring[s][m_idx][(t_curr + 4U) % FDIR_STEM_RING_LEN];

    run_dilated_branch_step(st, s, m_idx, mcat_slot, 0U,
                            d1_0, d1_1, stem_dst, bd1,
                            &feat[0], &feat[FDIR_BRANCH_FILTERS * 2U]);
    run_dilated_branch_step(st, s, m_idx, mcat_slot, FDIR_BRANCH_FILTERS,
                            d3_0, d3_1, stem_dst, bd3,
                            &feat[FDIR_BRANCH_FILTERS], &feat[FDIR_BRANCH_FILTERS * 3U]);

    if (!run_heads) {
        return;
    }

    /* 5. Tight Bottleneck Encoder (48 -> 20) + Decoders */
    int16_t feat_q10[FDIR_BRANCH_FILTERS * 4U];
    float enc_out[FDIR_ENC_DIM];
    int16_t enc_q10[FDIR_ENC_DIM];

    quantize_vec_q(feat, feat_q10, FDIR_BRANCH_FILTERS * 4U, 1024.0f);
    run_linear_q10_int8(feat_q10, FDIR_BRANCH_FILTERS * 4U, enc, enc_out, FDIR_ENC_DIM, true);
    quantize_vec_q(enc_out, enc_q10, FDIR_ENC_DIM, 1024.0f);

    run_linear_q10_int8(enc_q10, FDIR_ENC_DIM, dec_main, out_main, FDIR_MAIN_OUT_DIM, false);

    if (m_idx != 0U) {
        run_linear_q10_int8(enc_q10, FDIR_ENC_DIM, &w->m16_dec_h64, out_h64, FDIR_CH_PER_SUB, false);
        float raw_lv[FDIR_CH_PER_SUB];
        run_linear_q10_int8(enc_q10, FDIR_ENC_DIM, &w->m16_dec_logvar, raw_lv, FDIR_CH_PER_SUB, false);
        for (uint16_t c = 0U; c < FDIR_CH_PER_SUB; c++) {
            out_lv[c] = 0.4f + 2.8f * fast_tanhf(raw_lv[c] * (1.0f / 2.8f));
        }
    }
}

void FDIR_SystemInit(FDIR_SystemState_t *st)
{
    memset(st, 0, sizeof(FDIR_SystemState_t));
    for (uint16_t s = 0U; s < FDIR_NUM_SUBSYS; s++) {
        st->first_onset_t[s] = -1;
    }
    st->root_cause_sub = -1;
    st->root_cause_ch = -1;
}

FDIR_HealthState_t FDIR_SystemStep(FDIR_SystemState_t *st,
                                   const FDIR_SystemConfig_t *cfg,
                                   const float raw_32[FDIR_TOTAL_CH],
                                   const float c_orb[FDIR_CTX_DIM])
{
    const uint32_t t_curr = st->sample_count;
    const float inv_sqrt8 = 0.35355339059f;   /* 1 / sqrt(8) */
    const float inv_mewma_scale = 7.0f;       /* 1 / sqrt(0.04 / 1.96) = 7 exact */

    float z_curr[FDIR_NUM_SUBSYS][FDIR_CH_PER_SUB];
    float dy_curr[FDIR_NUM_SUBSYS][FDIR_CH_PER_SUB];
    float sub_prog_norm[FDIR_NUM_SUBSYS];
    float max_energy_sub[FDIR_NUM_SUBSYS];
    uint8_t max_energy_ch[FDIR_NUM_SUBSYS];

    int16_t c_orb_q10[FDIR_CTX_DIM];
    quantize_vec_q(c_orb, c_orb_q10, FDIR_CTX_DIM, 1024.0f);

    const bool win_ready = (t_curr + 1U >= FDIR_WIN_LEN);
    const uint32_t win_slot = t_curr & (FDIR_SPEC_LAG - 1U);

    for (uint16_t s = 0U; s < FDIR_NUM_SUBSYS; s++) {
        const FDIR_SubsysCalib_t *cal = &cfg->sub[s];
        const float *raw_s = &raw_32[s * FDIR_CH_PER_SUB];

        /* 1. Frozen Robust Baseline Normalization + Step Derivative + Guard */
        uint8_t g_flag = 0U;
        for (uint16_t c = 0U; c < FDIR_CH_PER_SUB; c++) {
            float v = raw_s[c];
            float sc = max_f(cal->norm_scale[c], 0.05f);
            float z = clamp_f((v - cal->norm_med[c]) / sc, -15.0f, 15.0f);
            z_curr[s][c] = z;
            dy_curr[s][c] = (t_curr > 0U) ? clamp_f(z - st->prev_z[s][c], -6.0f, 6.0f) : 0.0f;
            st->prev_z[s][c] = z;
            st->win_q11[s][win_slot][c] = pack_q11(z);

            if (t_curr > 0U) {
                float span = max_f(cal->lim_hi[c] - cal->lim_lo[c], 0.5f);
                float margin = 0.05f * span;
                if (!fast_isfinite(v) || (v < (cal->lim_lo[c] - margin)) || (v > (cal->lim_hi[c] + margin))) {
                    g_flag |= 1U;
                }
                bool is_dyn = ((cal->active_dyn_mask >> c) & 1U) != 0U;
                if (s == 1U && c >= 6U) { is_dyn = false; }
                if (is_dyn && abs_f(v - st->prev_raw[s][c]) < 1e-6f) {
                    if (st->freeze_run[s][c] < 255U) { st->freeze_run[s][c]++; }
                    if (st->freeze_run[s][c] >= FDIR_FLATLINE_TICKS) {
                        st->flatline_latch[s] = FDIR_FLATLINE_LATCH;
                    }
                } else {
                    st->freeze_run[s][c] = 0U;
                }
            }
            st->prev_raw[s][c] = v;
        }
        if (st->flatline_latch[s] > 0U) {
            g_flag |= 2U;
            st->flatline_latch[s]--;
        }
        if (s == 3U && t_curr > 0U) {
            st->link_drop_run = (raw_s[3] < 0.5f) ? ((st->link_drop_run < 255U) ? (uint8_t)(st->link_drop_run + 1U) : 255U) : 0U;
            st->i2c_err_run   = (raw_s[6] >= 1.5f) ? ((st->i2c_err_run < 255U) ? (uint8_t)(st->i2c_err_run + 1U) : 255U) : 0U;
            if (st->link_drop_run >= FDIR_LINK_DROP_PERSIST || st->i2c_err_run >= FDIR_I2C_ERR_PERSIST) {
                g_flag |= 4U;
            }
        }
        st->guard_flags[s] = g_flag;

        sub_prog_norm[s] = 0.0f;
        max_energy_sub[s] = 0.0f;
        max_energy_ch[s] = 0U;
        st->score_max[s] = 0.0f;
        st->score_comp[s] = 0.0f;
        st->score_mewma[s] = 0.0f;
        st->score_cusum[s] = 0.0f;
        st->score_h64[s] = 0.0f;
        st->score_prog[s] = 0.0f;
        st->state_sub[s] = FDIR_HEALTH_NOMINAL;

        /* 2. Always step causal incremental caches (M_4 & M_16); evaluate heads once W=32 ready */
        float new_p4[FDIR_MAIN_OUT_DIM], new_p16[FDIR_MAIN_OUT_DIM];
        float new_p64[FDIR_CH_PER_SUB], new_lv[FDIR_CH_PER_SUB];

        run_orbit_film_tcn_step(st, &cfg->weights, s, 0U, t_curr, c_orb_q10,
                                win_ready, new_p4, NULL, NULL);

        run_orbit_film_tcn_step(st, &cfg->weights, s, 1U, t_curr, c_orb_q10,
                                win_ready, new_p16, new_p64, new_lv);

        if (!win_ready) {
            continue;
        }

        /* 3. Causal Horizon Ring Buffer Read-Before-Write Alignment */
        uint32_t slot_h4  = t_curr & (FDIR_HORIZON_SHORT - 1U);
        uint32_t slot_h16 = t_curr & (FDIR_HORIZON_LONG - 1U);

        float al_p4[FDIR_MAIN_OUT_DIM], al_p16[FDIR_MAIN_OUT_DIM], al_lv16[FDIR_CH_PER_SUB];
        unpack_q11_vec(st->pred_h4_q11[s][slot_h4],   al_p4,  FDIR_MAIN_OUT_DIM);
        unpack_q11_vec(st->pred_h16_q11[s][slot_h16], al_p16, FDIR_MAIN_OUT_DIM);
        quantize_vec_q(new_p4,  st->pred_h4_q11[s][slot_h4],   FDIR_MAIN_OUT_DIM, 2048.0f);
        quantize_vec_q(new_p16, st->pred_h16_q11[s][slot_h16], FDIR_MAIN_OUT_DIM, 2048.0f);
        for (uint16_t c = 0U; c < FDIR_CH_PER_SUB; c++) {
            al_lv16[c] = unpack_logvar_u8(st->logvar_u8[s][slot_h16][c]);
            st->logvar_u8[s][slot_h16][c] = pack_logvar_u8(new_lv[c]);
        }

        float al_p64[FDIR_CH_PER_SUB];
        if (t_curr >= (FDIR_WIN_LEN - 1U + FDIR_HORIZON_TREND + 1U)) {
            uint32_t read_slot64 = ((t_curr - FDIR_HORIZON_TREND) / FDIR_TREND_STRIDE) & (FDIR_TREND_SLOTS - 1U);
            unpack_q11_vec(st->pred_h64_q11[s][read_slot64], al_p64, FDIR_CH_PER_SUB);
        } else {
            memset(al_p64, 0, sizeof(al_p64));
        }
        if ((t_curr & (FDIR_TREND_STRIDE - 1U)) == 0U || t_curr == (FDIR_WIN_LEN - 1U)) {
            uint32_t write_slot64 = (t_curr / FDIR_TREND_STRIDE) & (FDIR_TREND_SLOTS - 1U);
            quantize_vec_q(new_p64, st->pred_h64_q11[s][write_slot64], FDIR_CH_PER_SUB, 2048.0f);
        }

        /* 4. Variance-Adaptive Residuals, Huber Clip, Leaky CUSUM & MEWMA */
        float r_clip[FDIR_CH_PER_SUB], e_vec[FDIR_CH_PER_SUB];

        bool h4_ready  = (t_curr >= (FDIR_WIN_LEN - 1U + FDIR_HORIZON_SHORT));
        bool h16_ready = (t_curr >= (FDIR_WIN_LEN - 1U + FDIR_HORIZON_LONG));
        bool h64_ready = (t_curr >= (FDIR_WIN_LEN - 1U + FDIR_HORIZON_TREND + 1U));

        float s_max = 0.0f, s_cusum = 0.0f, s_h64 = 0.0f;
        for (uint16_t c = 0U; c < FDIR_CH_PER_SUB; c++) {
            float cmask = (((cal->dyn_mask >> c) & 1U) != 0U) ? 1.0f : 0.0f;
            float sig_f = max_f(cal->sigma_cal[c], FDIR_SIG_CAL_FLOOR);
            float inv_sig = (1.0f / sig_f) * cmask;
            float inv_sig_dy = inv_sig * (1.0f / 1.2f);
            float zc = z_curr[s][c];
            float dyc = dy_curr[s][c];
            float mu = cal->mu_res[c];

            float v_r4    = h4_ready  ? ((zc - al_p4[c] - 0.5f * mu) * inv_sig) : 0.0f;
            float v_rdy4  = h4_ready  ? ((dyc - al_p4[c + 8U]) * inv_sig_dy) : 0.0f;

            float eff_std = 1.0f;
            float v_r16 = 0.0f, v_rdy16 = 0.0f, v_r64 = 0.0f;
            if (h16_ready) {
                float pvar = fast_expf(al_lv16[c]);
                eff_std = fast_sqrtf(pvar + sig_f * sig_f);
                float inv_eff = (1.0f / eff_std) * cmask;
                v_r16   = (zc - al_p16[c] - mu) * inv_eff;
                v_rdy16 = (dyc - al_p16[c + 8U]) * (inv_eff * (1.0f / 1.2f));
            }
            if (h64_ready) {
                float d64 = max_f(eff_std * 1.35f, 0.35f);
                v_r64 = ((zc - al_p64[c] - mu) / d64) * cmask;
            }

            float ev = max_f(max_f(abs_f(v_r4), abs_f(v_rdy4)), max_f(abs_f(v_r16), abs_f(v_rdy16)));
            e_vec[c] = ev;
            s_max = max_f(s_max, ev);
            s_h64 = max_f(s_h64, abs_f(v_r64));

            float rc = clamp_f(v_r16, -FDIR_HUBER_CLIP, FDIR_HUBER_CLIP);
            r_clip[c] = rc;

            if (h16_ready) {
                st->cusum_p[s][c] = update_cusum_val(st->cusum_p[s][c], rc - FDIR_CUSUM_K);
                st->cusum_m[s][c] = update_cusum_val(st->cusum_m[s][c], -rc - FDIR_CUSUM_K);
                st->mewma_z[s][c] = (1.0f - FDIR_MEWMA_LAMBDA) * st->mewma_z[s][c] + FDIR_MEWMA_LAMBDA * rc;
            }
            s_cusum = max_f(s_cusum, max_f(st->cusum_p[s][c], st->cusum_m[s][c]));
        }

        /* 5. Robust Shrinkage Mahalanobis (L_s^T r and L_s^T z_mewma_std) */
        float sq_comp = 0.0f, sq_mewma = 0.0f;
        float w_mewma[FDIR_CH_PER_SUB];
        for (uint16_t c = 0U; c < FDIR_CH_PER_SUB; c++) {
            float acc_c = 0.0f, acc_m = 0.0f;
            for (uint16_t r = c; r < FDIR_CH_PER_SUB; r++) {
                uint32_t pidx = ((uint32_t)r * (r + 1U)) / 2U + c;
                float lrc = cal->chol_L_packed[pidx];
                acc_c += r_clip[r] * lrc;
                acc_m += (st->mewma_z[s][r] * inv_mewma_scale) * lrc;
            }
            w_mewma[c] = acc_m;
            sq_comp  += acc_c * acc_c;
            sq_mewma += acc_m * acc_m;
        }
        float s_comp  = fast_sqrtf(sq_comp) * inv_sqrt8;
        float s_mewma = fast_sqrtf(sq_mewma) * inv_sqrt8;

        st->score_max[s]   = s_max;
        st->score_comp[s]  = s_comp;
        st->score_mewma[s] = s_mewma;
        st->score_cusum[s] = s_cusum;
        st->score_h64[s]   = s_h64;

        const float inv_tau_c = 1.0f / cal->tau_cusum_warn;
        float n_mewma = s_mewma / cal->tau_mewma_warn;
        float n_cusum = s_cusum * inv_tau_c;
        float n_h64   = 0.85f * (s_h64 / cal->tau_h64_warn);
        float s_prog  = max_f(n_mewma, max_f(n_cusum, n_h64));
        st->score_prog[s] = s_prog;
        sub_prog_norm[s]  = s_prog;

        /* Dominant channel attribution */
        float best_ch_score = -1.0f;
        uint8_t best_ch = 0U;
        for (uint16_t c = 0U; c < FDIR_CH_PER_SUB; c++) {
            float cus_c = max_f(st->cusum_p[s][c], st->cusum_m[s][c]) * inv_tau_c;
            float contrib = abs_f(w_mewma[c]) + 0.5f * cus_c + 0.5f * e_vec[c];
            if (contrib > best_ch_score) {
                best_ch_score = contrib;
                best_ch = (uint8_t)c;
            }
        }
        max_energy_ch[s] = best_ch;
        max_energy_sub[s] = max_f(s_prog, max_f(s_max / cal->tau_max_warn, s_comp / cal->tau_comp_warn));

        /* 6. Per-Subsystem 3-Tier State Decision (w/ Compact 8-Lag Spectral Guard & ECSS Leaky Persistence) */
        float s_spec = compute_spectral_err_sub(st, s, t_curr, cal);
        bool is_crit_raw = (g_flag != 0U)
                        || (s_max >= cal->tau_max_crit)
                        || (s_comp >= cal->tau_comp_crit)
                        || (s_cusum >= cal->tau_cusum_crit);
        bool is_warn_raw = (s_max >= cal->tau_max_warn)
                        || (s_comp >= cal->tau_comp_warn)
                        || (s_spec >= cal->tau_spec_warn)
                        || (s_mewma >= cal->tau_mewma_warn)
                        || (s_cusum >= cal->tau_cusum_warn)
                        || (s_h64 >= cal->tau_h64_warn);

        st->crit_persist[s] = leaky_inc_u8(st->crit_persist[s], is_crit_raw, FDIR_PERSIST_CRIT + 2U);
        st->warn_persist[s] = leaky_inc_u8(st->warn_persist[s], is_warn_raw || is_crit_raw, FDIR_PERSIST_WARN + 2U);

        if (g_flag != 0U || st->crit_persist[s] >= FDIR_PERSIST_CRIT) {
            st->state_sub[s] = FDIR_HEALTH_CRITICAL;
        } else if (st->warn_persist[s] >= FDIR_PERSIST_WARN) {
            st->state_sub[s] = FDIR_HEALTH_WARNING;
        } else {
            st->state_sub[s] = FDIR_HEALTH_NOMINAL;
        }

        if (max_energy_sub[s] >= 0.75f && st->first_onset_t[s] < 0) {
            st->first_onset_t[s] = (int32_t)t_curr;
        } else if (max_energy_sub[s] < 0.45f && st->state_sub[s] == FDIR_HEALTH_NOMINAL) {
            st->first_onset_t[s] = -1;
        }
    }

    /* 7. System-Level chi^2_32 Fusion & Root-Cause Isolation */
    float sum_sq_sys = 0.0f;
    FDIR_HealthState_t sys_st = FDIR_HEALTH_NOMINAL;
    for (uint16_t s = 0U; s < FDIR_NUM_SUBSYS; s++) {
        sum_sq_sys += sub_prog_norm[s] * sub_prog_norm[s];
        if (st->state_sub[s] > sys_st) { sys_st = st->state_sub[s]; }
    }
    float s_sys_prog = fast_sqrtf(sum_sq_sys * 0.25f);
    st->score_sys_prog = s_sys_prog;

    st->sys_warn_persist = leaky_inc_u8(st->sys_warn_persist, s_sys_prog >= cfg->tau_sys_prog_warn, FDIR_SYS_WARN_PERSIST + 2U);
    if (sys_st < FDIR_HEALTH_CRITICAL && s_sys_prog >= cfg->tau_sys_prog_crit) {
        sys_st = FDIR_HEALTH_CRITICAL;
    } else if (sys_st == FDIR_HEALTH_NOMINAL && st->sys_warn_persist >= FDIR_SYS_WARN_PERSIST) {
        sys_st = FDIR_HEALTH_WARNING;
    }
    st->state_sys = sys_st;

    if (sys_st > FDIR_HEALTH_NOMINAL) {
        float best_cand = -1.0f;
        uint16_t best_sub = 0U;
        for (uint16_t s = 0U; s < FDIR_NUM_SUBSYS; s++) {
            float early_bonus = (st->first_onset_t[s] >= 0 && ((int32_t)t_curr - st->first_onset_t[s]) >= 5) ? 1.25f : 1.0f;
            float cand = max_energy_sub[s] * early_bonus;
            if (st->state_sub[s] == sys_st) { cand *= 1.3f; }
            if (cand > best_cand) {
                best_cand = cand;
                best_sub = s;
            }
        }
        st->root_cause_sub = (int8_t)best_sub;
        st->root_cause_ch  = (int8_t)max_energy_ch[best_sub];
    } else {
        st->root_cause_sub = -1;
        st->root_cause_ch  = -1;
    }

    st->sample_count++;
    return sys_st;
}
