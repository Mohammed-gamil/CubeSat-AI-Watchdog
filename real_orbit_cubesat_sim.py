import numpy as np
from datetime import datetime, timedelta
from sgp4.api import Satrec, jday
from scipy.spatial.transform import Rotation
import ppigrf

# ==============================================================================
# 0. الإعدادات المديولر (غيّر التردد وعدد الرحلات من هنا)
# ==============================================================================
SAMPLING_HZ = 1.0          # تردد أخذ العينات (0.5Hz | 1.0Hz | 2.0Hz)
EPISODE_HOURS = 8.0        # مدة كل رحلة مدارية (~5 مدارات كاملة)
NUM_NOMINAL_EPISODES = 4   # 4 رحلات سليمة بزاوية بيتا (Beta Angle) وظروف متنوعة

# ==============================================================================
# 1. دوال الميكانيكا المدارية والبيئة الفضائية
# ==============================================================================
def build_orbital_sat(raan_deg=120.0, inc_deg=97.6):
    """إنشاء مدار SSO بزاوية RAAN متغيرة لتنويع زاوية الشمس (Beta Angle)."""
    l1 = "1 99999U 26001A   26338.50000000  .00001200  00000-0  65000-4 0  9991"
    l2 = f"2 99999 {inc_deg:8.4f} {raan_deg:8.4f} 0011000  90.0000 270.0000 15.05000000    15"
    return Satrec.twoline2rv(l1, l2)

def eci_to_geodetic(r_eci, gmst_rad):
    x, y, z = r_eci
    lon = (np.arctan2(y, x) - gmst_rad + np.pi) % (2 * np.pi) - np.pi
    lat = np.arctan2(z, np.hypot(x, y))
    alt_km = np.linalg.norm(r_eci) - 6371.0
    return np.degrees(lat), np.degrees(lon), alt_km

def compute_sun_eci(jd):
    n = jd - 2451545.0
    L = np.radians((280.460 + 0.9856474 * n) % 360.0)
    g = np.radians((357.528 + 0.9856003 * n) % 360.0)
    lam = L + np.radians(1.915) * np.sin(g) + np.radians(0.020) * np.sin(2 * g)
    eps = np.radians(23.439 - 0.0000004 * n)
    s = np.array([np.cos(lam), np.cos(eps) * np.sin(lam), np.sin(eps) * np.sin(lam)])
    return s / np.linalg.norm(s)

def check_eclipse(r_eci, sun_u):
    proj = np.dot(r_eci, sun_u)
    if proj >= 0:
        return 0.0
    return 1.0 if np.linalg.norm(r_eci - proj * sun_u) < 6371.0 else 0.0

def compute_radiation_index(lat, lon):
    """مؤشر الإشعاع المداري (SAA عند جنوب الأطلسي + المناطق القطبية)."""
    saa_dist = np.hypot((lat + 25.0) / 18.0, (lon + 45.0) / 28.0)
    saa_flux = np.exp(-0.5 * (saa_dist ** 2))
    polar_flux = np.clip((abs(lat) - 55.0) / 35.0, 0.0, 1.0) ** 1.5
    return float(np.clip(0.15 + 0.85 * max(saa_flux, polar_flux), 0.0, 1.0))

def quantize_12bit_adc(val, v_min, v_max):
    """محاكاة تكميم 12-bit ADC الحقيقي (4096 مستوى) جوه الـ STM32."""
    clipped = np.clip(val, v_min, v_max)
    step = (v_max - v_min) / 4095.0
    return np.round((clipped - v_min) / step) * step + v_min

# ==============================================================================
# 2. نماذج الحساسات غير المثالية (Non-Ideal Sensor Transfer Functions)
# ==============================================================================
class NonIdealSensorSuite:
    def __init__(self, rng):
        self.rng = rng
        # 1. Sun Sensor (BPW34 Photodiodes: Dark Current + Cosine Non-linearity)
        self.sun_dark_i0 = rng.uniform(0.008, 0.015, 3)
        self.sun_gain_err = rng.uniform(0.96, 1.04, 3)
        self.sun_nonlin_k3 = rng.uniform(-0.04, -0.02, 3)

        # 2. Magnetometer (Hard-Iron + Soft-Iron + Thermal Drift)
        self.mag_hard_iron = rng.uniform(-2.5, 2.5, 3)
        self.mag_soft_iron = np.eye(3) + rng.normal(0, 0.025, (3, 3))
        self.mag_temp_coeff = rng.uniform(-0.03, 0.03, 3)

        # 3. MEMS Gyroscope (Random Walk Bias + Scale Factor Non-linearity)
        self.gyro_bias = rng.uniform(-0.002, 0.002, 3)
        self.gyro_sf_err = rng.uniform(0.985, 1.015, 3)
        self.gyro_nonlin = rng.uniform(-0.05, 0.05, 3)

        # 4. Reaction Wheel Friction (Coulomb Stiction + Viscous)
        self.rw_coulomb = rng.uniform(12.0, 18.0, 3)
        self.rw_viscous = rng.uniform(0.022, 0.030, 3)

    def read_sun_sensor(self, sun_true_body, eclipse, temp_c, extra_dark=0.0, extra_bias=None):
        albedo = self.rng.normal(0, 0.012, 3) if eclipse == 0.0 else np.zeros(3)
        inc = np.clip(sun_true_body + albedo, -1.0, 1.0)
        nonlin_resp = self.sun_gain_err * (inc + self.sun_nonlin_k3 * (inc ** 3))
        dark_current = self.sun_dark_i0 * (2.0 ** ((temp_c - 25.0) / 10.0)) + extra_dark
        raw_out = nonlin_resp + dark_current + self.rng.normal(0, 0.006, 3)
        if extra_bias is not None:
            raw_out += extra_bias
        return quantize_12bit_adc(raw_out, -1.05, 1.05)

    def read_magnetometer(self, mag_true_body_uT, temp_c):
        distorted = (self.mag_soft_iron @ mag_true_body_uT) + self.mag_hard_iron
        thermal_drift = self.mag_temp_coeff * (temp_c - 25.0)
        out = distorted + thermal_drift + self.rng.normal(0, 0.25, 3)
        return np.clip(out, -100.0, 100.0)

    def read_star_tracker(self, q_true, omega_norm, sun_body, eclipse, force_invalid=False):
        sun_angle_cos = sun_body[2] if eclipse == 0.0 else -1.0
        blinded = (eclipse == 0.0) and (sun_angle_cos > 0.85)
        valid = 0.0 if (blinded or force_invalid or omega_norm > 0.08) else 1.0
        noise_std = 0.0008 + 0.04 * omega_norm
        q_meas = q_true + self.rng.normal(0, noise_std, 4)
        q_meas /= (np.linalg.norm(q_meas) + 1e-8)
        return q_meas, valid

    def read_gyro(self, omega_true, temp_c, dt, extra_bias=None):
        self.gyro_bias += self.rng.normal(0, 1.5e-5 * np.sqrt(dt), 3)
        thermal_b = 5e-5 * (temp_c - 25.0)
        nonlin_w = self.gyro_sf_err * omega_true + self.gyro_nonlin * (omega_true ** 2) * np.sign(omega_true)
        out = nonlin_w + self.gyro_bias + thermal_b + self.rng.normal(0, 0.0006, 3)
        if extra_bias is not None:
            out += extra_bias
        return np.clip(out, -0.5, 0.5)

# ==============================================================================
# 3. محاكي الرحلة المدارية الشامل (64 قناة + الظواهر الـ 5 الواقعية)
# ==============================================================================
def simulate_non_ideal_flight(hours, fs, seed=42, raan_deg=120.0, inject_faults=False):
    rng = np.random.default_rng(seed)
    sensors = NonIdealSensorSuite(rng)
    sat = build_orbital_sat(raan_deg=raan_deg)

    t0 = datetime(2026, 12, 4, 0, 0, 0) + timedelta(hours=float(rng.uniform(0, 48)))
    dt = 1.0 / fs
    N = int(hours * 3600 * fs)

    raw = np.zeros((N, 43), dtype=np.float32)
    ctx = np.zeros((N, 3), dtype=np.float32)
    fault_labels = np.zeros(N, dtype=np.int32)

    q_att = Rotation.random(random_state=seed)
    omega = rng.uniform(-0.003, 0.003, 3)
    rw_rpm = rng.uniform(-1500.0, 1500.0, 3)
    temps = rng.uniform(18.0, 26.0, 7)
    hb_counter = 0
    b_ned_cached = np.array([25000.0, 2000.0, 35000.0])

    # متغيرات البطارية (Battery SoC) وتتبع الخروج من الظل (Cold Panel Surge)
    battery_soc = rng.uniform(0.78, 0.92)
    prev_eclipse = 0.0
    eclipse_exit_timer = 0.0

    fault_windows = {}
    if inject_faults:
        seg_len = int(200 * fs)
        positions = np.linspace(int(N * 0.08), int(N * 0.88), 7, dtype=int)
        for fid, st in enumerate(positions, start=1):
            fault_windows[fid] = (st, min(st + seg_len, N))

    for i in range(N):
        t_curr = t0 + timedelta(seconds=i * dt)
        jd, fr = jday(t_curr.year, t_curr.month, t_curr.day,
                      t_curr.hour, t_curr.minute, t_curr.second + t_curr.microsecond * 1e-6)
        _, r_eci, _ = sat.sgp4(jd, fr)
        r_eci = np.array(r_eci)

        gmst = (280.46061837 + 360.98564736629 * ((jd + fr) - 2451545.0)) % 360.0
        lat, lon, alt = eci_to_geodetic(r_eci, np.radians(gmst))
        sun_eci = compute_sun_eci(jd + fr)
        eclipse = check_eclipse(r_eci, sun_eci)
        rad_idx = compute_radiation_index(lat, lon)

        # تتبع لحظة الخروج من الظل للشمس (Cold Panel Inrush Surge لمدة 90 ثانية)
        if prev_eclipse == 1.0 and eclipse == 0.0:
            eclipse_exit_timer = 90.0
        prev_eclipse = eclipse
        if eclipse_exit_timer > 0:
            eclipse_exit_timer = max(0.0, eclipse_exit_timer - dt)
        cold_panel_boost = (eclipse_exit_timer / 90.0) * 0.18 # +18% تيار/جهد شحن مؤقت

        if i % max(1, int(5 * fs)) == 0:
            Be, Bn, Bu = ppigrf.igrf(lon, lat, alt, t_curr)
            b_ned_cached = np.array([Bn.item(), Be.item(), -Bu.item()], dtype=np.float32)

        # أوضاع التشغيل
        over_egypt = (22.0 <= lat <= 32.0) and (24.0 <= lon <= 36.0)
        if over_egypt and eclipse == 0.0:
            mode = 2.0 # Imaging
            target_omega = np.array([0.020 * np.sin(0.04 * i * dt), -0.016 * np.cos(0.04 * i * dt), 0.006])
        elif rad_idx > 0.88:
            mode = 0.0 # Safe Mode
            target_omega = np.array([0.0004, -0.0004, 0.0003])
        else:
            mode = 1.0 # Sun-Pointing Charging
            target_omega = np.array([0.0011, 0.0002, -0.0003])

        active_fault = 0
        for fid, (st, en) in fault_windows.items():
            if st <= i < en:
                active_fault = fid
                fault_labels[i] = fid
                break

        # الديناميكا الدورانية للقمر والعجلات
        alpha_sat = (target_omega - omega) * 0.4
        omega = omega + alpha_sat * dt
        q_att = q_att * Rotation.from_rotvec(omega * dt)
        R_body_from_eci = q_att.inv().as_matrix()

        rw_accel = -alpha_sat * 18000.0
        if active_fault == 1: # Fault 1: RW Bearing Friction / Stall
            rw_rpm = rw_rpm * 0.96 + rng.normal(0, 2.0, 3)
        else:
            rw_rpm = np.clip(rw_rpm + rw_accel * dt + rng.normal(0, 1.2, 3), -6000.0, 6000.0)

        sun_true_b = (R_body_from_eci @ sun_eci) * (1.0 - eclipse)
        mag_true_b = R_body_from_eci @ (b_ned_cached / 1000.0)

        sun_meas = sensors.read_sun_sensor(
            sun_true_b, eclipse, temps[0],
            extra_dark=(0.35 if active_fault == 6 else 0.0),
            extra_bias=(np.array([0.45, -0.40, 0.30]) if active_fault == 6 else None)
        )
        mag_meas = sensors.read_magnetometer(mag_true_b, temps[1])
        st_q, st_valid = sensors.read_star_tracker(
            q_att.as_quat(), np.linalg.norm(omega), sun_true_b, eclipse,
            force_invalid=(active_fault == 2)
        )
        gyro_meas = sensors.read_gyro(
            omega, temps[3], dt,
            extra_bias=(np.array([0.045, -0.038, 0.030]) if active_fault == 4 else None)
        )

        # حساب التيارات الفيزيائية + تأثير خروج الألواح من الظل
        i_sun  = ((16.0 if eclipse == 0 else 4.0) + 15.0 * np.sum(np.maximum(sun_meas, 0))) * (1.0 + cold_panel_boost) + rng.normal(0, 0.4)
        i_mag  = 11.5 + rng.normal(0, 0.25)
        i_st   = (340.0 if mode == 2.0 else 190.0) * (2.3 if active_fault == 2 else 1.0) + rng.normal(0, 5.0)
        i_adcs = (95.0 if mode == 2.0 else 65.0) + rng.normal(0, 2.0)

        stiction_i = np.sum(sensors.rw_coulomb * np.tanh(np.abs(rw_rpm) / 40.0))
        viscous_i  = np.sum(sensors.rw_viscous * np.abs(rw_rpm))
        i_rw = 45.0 + stiction_i + viscous_i + 0.75 * np.sum(np.abs(rw_accel)) + rng.normal(0, 5.0)
        if active_fault == 1:
            i_rw += 460.0

        i_gps  = (48.0 if st_valid > 0 else 62.0) + rng.normal(0, 1.5)
        cpu_ld = (68.0 if mode == 2.0 else 32.0) + 10.0 * rad_idx + rng.normal(0, 2.0)
        if active_fault == 7:
            cpu_ld = 97.5
        i_obc  = 70.0 + 0.6 * cpu_ld + rng.normal(0, 1.5)

        # تحديث حالة شحن البطارية (SoC) وتأثيرها على خطوط الجهد + Ground Bounce
        net_charge = (0.00004 if eclipse == 0.0 else -0.000055) * dt
        battery_soc = np.clip(battery_soc + net_charge, 0.45, 0.98)
        soc_droop = (1.0 - battery_soc) * 0.06
        ground_bounce = 0.000012 * i_rw # تداخل أرضي من خط 12V على 3.3V

        v_3v3 = quantize_12bit_adc(3.30 - 0.00016 * (i_sun + i_mag + i_adcs + i_gps + i_obc) - 0.2 * soc_droop + ground_bounce + rng.normal(0, 0.003), 2.8, 3.5)
        v_5v0 = quantize_12bit_adc(5.00 - 0.00028 * i_st - 0.3 * soc_droop + rng.normal(0, 0.005), 4.2, 5.3)
        v_12v = quantize_12bit_adc(12.00 - 0.00065 * i_rw - soc_droop - (2.5 if active_fault == 5 else 0.0) + rng.normal(0, 0.012), 8.0, 12.6)

        # تكميم التيارات لـ 12-bit ADC
        i_sun  = quantize_12bit_adc(i_sun, 0.0, 100.0)
        i_mag  = quantize_12bit_adc(i_mag, 0.0, 50.0)
        i_st   = quantize_12bit_adc(i_st, 0.0, 1000.0)
        i_adcs = quantize_12bit_adc(i_adcs, 0.0, 300.0)
        i_rw   = quantize_12bit_adc(i_rw, 0.0, 1500.0)
        i_gps  = quantize_12bit_adc(i_gps, 0.0, 200.0)
        i_obc  = quantize_12bit_adc(i_obc, 0.0, 300.0)

        # الديناميكا الحرارية RC
        t_env = 35.0 if eclipse == 0.0 else -15.0
        powers_w = np.array([
            v_3v3 * i_sun, v_3v3 * i_mag, v_5v0 * i_st,
            v_3v3 * i_adcs, v_12v * i_rw, v_3v3 * i_gps, v_3v3 * i_obc
        ]) * 1e-3
        temps += dt * (0.016 * powers_w - 0.0025 * (temps - t_env)) + rng.normal(0, 0.025, 7)
        if active_fault == 7:
            temps[6] += 0.14 * dt

        gps_fix = 1.0 if (rad_idx < 0.90 and st_valid > 0.0) else 0.0
        lat_meas = lat + rng.normal(0, 0.0004) + (35.0 if active_fault == 3 else 0.0)
        lon_meas = lon + rng.normal(0, 0.0004) - (48.0 if active_fault == 3 else 0.0)
        alt_meas = alt + rng.normal(0, 0.025)

        if active_fault == 4 and (i % 2 == 0):
            hb_counter = hb_counter
        else:
            hb_counter = (hb_counter + 1) % 256

        raw[i] = [
            sun_meas[0], sun_meas[1], sun_meas[2], v_3v3, i_sun, temps[0],
            mag_meas[0], mag_meas[1], mag_meas[2], v_3v3, i_mag, temps[1],
            st_q[0], st_q[1], st_q[2], st_q[3], v_5v0, i_st, temps[2],
            gyro_meas[0], gyro_meas[1], gyro_meas[2], float(hb_counter), v_3v3, i_adcs, temps[3],
            rw_rpm[0], rw_rpm[1], rw_rpm[2], v_12v, i_rw, temps[4],
            lat_meas, lon_meas, alt_meas, gps_fix, v_3v3, i_gps, temps[5],
            cpu_ld, v_3v3, i_obc, temps[6]
        ]
        ctx[i] = [eclipse, rad_idx, mode]

        # ----------------------------------------------------------------------
        # ظاهرة واقعية (1): Packet Drop / 1-Step UART Jitter بين ADCS و OBC (1.5%)
        # ----------------------------------------------------------------------
        if i > 2 and active_fault == 0 and rng.random() < 0.015:
            raw[i, 6:32] = raw[i - 1, 6:32] # تكرار آخر فريم ADCS وصل

        # ----------------------------------------------------------------------
        # ظاهرة واقعية (2): نبضات إشعاع عابرة (1-Step SEU Glitch) في SAA/القطبين
        # ----------------------------------------------------------------------
        if i > 2 and active_fault == 0 and rng.random() < (0.004 * rad_idx):
            ch_glitch = int(rng.choice([0, 6, 17, 19, 30]))
            raw[i, ch_glitch] += float(rng.choice([-1.0, 1.0])) * (0.25 * np.abs(raw[i, ch_glitch]) + 0.1)

    # حساب الـ 18 Gradient Channels -> الإجمالي 64 قناة
    grad_indices = [4, 10, 17, 24, 30, 37, 41, 3, 16, 29, 19, 20, 21, 26, 27, 28, 34, 42]
    grads = np.vstack([np.zeros((1, 18), dtype=np.float32), np.diff(raw[:, grad_indices], axis=0)])
    data_64 = np.hstack([raw, ctx, grads])
    return data_64, fault_labels

if __name__ == "__main__":
    print(f"Simulating Space-Realistic Non-Ideal 64-Ch CubeSat Telemetry @ {SAMPLING_HZ} Hz...")
    raan_angles = [45.0, 110.0, 175.0, 240.0] # تنويع زاوية بيتا المدارية (Beta Angle)
    nom_episodes = [
        simulate_non_ideal_flight(EPISODE_HOURS, SAMPLING_HZ, seed=100 + k, raan_deg=raan_angles[k], inject_faults=False)[0]
        for k in range(NUM_NOMINAL_EPISODES)
    ]
    X_nom = np.stack(nom_episodes, axis=0) # [4, T, 64]
    X_tst, y_tst = simulate_non_ideal_flight(EPISODE_HOURS, SAMPLING_HZ, seed=999, raan_deg=140.0, inject_faults=True)

    out_name = f"cubesat_space_realistic_64ch_fs{SAMPLING_HZ}.npz"
    np.savez_compressed(out_name, X_nom=X_nom, X_tst=X_tst, y_tst=y_tst, fs=SAMPLING_HZ)
    print(f"[SAVED] {out_name} | X_nom: {X_nom.shape} | X_tst: {X_tst.shape} | Fault steps: {np.sum(y_tst > 0)}")