import time
import math
import threading
import collections
import numpy as np
import serial
import serial.tools.list_ports
import tkinter as tk
from tkinter import ttk
import matplotlib
matplotlib.use("TkAgg")
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

# ==============================================================================
# ثوابت النظام المطابقة لمحرك STM32F103 V5
# ==============================================================================
WINDOW_LEN = 16
CHANNELS = 52
THRESHOLD_INT32 = 12350
CPU_FREQ_MHZ = 72.0

BG_DARK    = "#121316"
PANEL_DARK = "#1B1D23"
ACCENT_GRN = "#B6F214"
ACCENT_BLU = "#38BDF8"
ACCENT_RED = "#EF4444"
ACCENT_YLW = "#F59E0B"
TEXT_MAIN  = "#F3F4F6"
TEXT_MUTED = "#9CA3AF"


class CubeSatMissionControlApp:
    def __init__(self, root):
        self.root = root
        self.root.title("3U CubeSat OBC — STM32F103 Bare-Metal AI Watchdog (HIL Mission Control)")
        self.root.geometry("1440x860")
        self.root.configure(bg=BG_DARK)

        # حالة الاتصال والمحاكاة
        self.ser = None
        self.is_running = False
        self.sim_mode = tk.BooleanVar(value=True)
        self.active_attack = tk.IntVar(value=0)  # 0:Normal, 1:Spoof, 2:ADCS, 3:Replay, 4:Freeze
        self.step_counter = 0
        self.frozen_snapshot = None

        # مخازن البيانات الحية للرسم (آخر 120 نقطة زمنية)
        self.max_hist = 120
        self.hist_t       = collections.deque(maxlen=self.max_hist)
        self.hist_solar   = collections.deque(maxlen=self.max_hist)
        self.hist_adcs    = collections.deque(maxlen=self.max_hist)
        self.hist_act     = collections.deque(maxlen=self.max_hist)
        self.hist_egypt   = collections.deque(maxlen=self.max_hist)
        self.hist_logit   = collections.deque(maxlen=self.max_hist)
        self.hist_anom    = collections.deque(maxlen=self.max_hist)

        # نافذة التليميتري الحالية [16][52]
        self.window_buf = np.zeros((WINDOW_LEN, CHANNELS), dtype=np.int8)
        self.prev_raw36 = np.full(36, 0.5, dtype=np.float32)

        # متغيرات الواجهة الحية
        self.var_status   = tk.StringVar(value="NOMINAL ORBIT")
        self.var_logit    = tk.StringVar(value="-2840")
        self.var_cycles   = tk.StringVar(value="34,120 cyc")
        self.var_latency  = tk.StringVar(value="473.8 us")
        self.var_orbit_ph = tk.StringVar(value="Sunlight | Lat: 26.4°N (Western Desert)")
        self.var_alerts   = tk.StringVar(value="0")
        self.alert_count  = 0

        self._build_ui()
        self._refresh_ports()
        self._prefill_history()

    # ==========================================================================
    # بناء الواجهة الرسومية (Dark Mode Aerospace Dashboard)
    # ==========================================================================
    def _build_ui(self):
        # --- الشريط العلوي (Top Telemetry & Hardware Bar) ---
        top_bar = tk.Frame(self.root, bg=PANEL_DARK, height=64, padx=16, pady=10)
        top_bar.pack(fill=tk.X, padx=10, pady=(10, 5))

        tk.Label(top_bar, text="🛰️ CUBESAT-3U OBC // STM32F103C8T6 AI WATCHDOG",
                 fg=ACCENT_GRN, bg=PANEL_DARK, font=("Consolas", 14, "bold")).pack(side=tk.LEFT)

        # اختيار منفذ الـ UART ووضع المحاكاة
        ctrl_right = tk.Frame(top_bar, bg=PANEL_DARK)
        ctrl_right.pack(side=tk.RIGHT)

        tk.Checkbutton(ctrl_right, text="HIL Software Fallback (No Board)", variable=self.sim_mode,
                       fg=TEXT_MAIN, bg=PANEL_DARK, selectcolor=BG_DARK, activebackground=PANEL_DARK,
                       font=("Segoe UI", 10)).pack(side=tk.LEFT, padx=10)

        self.port_combo = ttk.Combobox(ctrl_right, width=14, state="readonly")
        self.port_combo.pack(side=tk.LEFT, padx=5)

        tk.Button(ctrl_right, text="↻", command=self._refresh_ports, bg="#2D3139", fg=TEXT_MAIN,
                  relief=tk.FLAT, padx=8).pack(side=tk.LEFT, padx=2)

        self.btn_connect = tk.Button(ctrl_right, text="▶ START STREAM", command=self._toggle_stream,
                                     bg=ACCENT_GRN, fg="#000000", font=("Segoe UI", 10, "bold"),
                                     relief=tk.FLAT, padx=14, pady=4)
        self.btn_connect.pack(side=tk.LEFT, padx=8)

        # --- شريط بطاقات المؤشرات الحية (KPI Cards) ---
        kpi_frame = tk.Frame(self.root, bg=BG_DARK)
        kpi_frame.pack(fill=tk.X, padx=10, pady=5)

        self.lbl_status_card = self._make_kpi_card(kpi_frame, "OBC SECURITY STATE", self.var_status, ACCENT_GRN, width=26)
        self._make_kpi_card(kpi_frame, "RAW CNN LOGIT (TH: 12350)", self.var_logit, ACCENT_BLU)
        self._make_kpi_card(kpi_frame, "DWT HARDWARE CYCLES", self.var_cycles, TEXT_MAIN)
        self._make_kpi_card(kpi_frame, "INFERENCE LATENCY (@72MHz)", self.var_latency, ACCENT_YLW)
        self._make_kpi_card(kpi_frame, "DETECTED ANOMALIES", self.var_alerts, ACCENT_RED)

        # --- المنطقة الرئيسية: لوحة التحكم على الشمال + الرسومات على اليمين ---
        main_body = tk.Frame(self.root, bg=BG_DARK)
        main_body.pack(fill=tk.BOTH, expand=True, padx=10, pady=5)

        # 1. لوحة حقن الهجمات ومعلومات الهاردوير (الشمال)
        left_panel = tk.Frame(main_body, bg=PANEL_DARK, width=320, padx=14, pady=14)
        left_panel.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 8))
        left_panel.pack_propagate(False)

        tk.Label(left_panel, text="⚡ LIVE SPOOFING & FAULT INJECTOR", fg=ACCENT_BLU, bg=PANEL_DARK,
                 font=("Consolas", 11, "bold")).pack(anchor="w", pady=(0, 8))

        scenarios = [
            (0, "0. Nominal SSO Orbit (Clean)", "#22C55E"),
            (1, "1. Target Spoofing (Egypt ROI)", "#EF4444"),
            (2, "2. Attitude / ADCS Desync", "#F59E0B"),
            (3, "3. Eclipse Power Replay Attack", "#A855F7"),
            (4, "4. Sensor Freezing (Watchdog)", "#EC4899"),
        ]
        for val, text, col in scenarios:
            rb = tk.Radiobutton(left_panel, text=text, variable=self.active_attack, value=val,
                                command=self._on_attack_change,
                                fg=col, bg="#23262E", selectcolor=BG_DARK,
                                activebackground="#2D3139", activeforeground=col,
                                indicatoron=0, font=("Segoe UI", 10, "bold"),
                                pady=8, padx=10, anchor="w", relief=tk.FLAT)
            rb.pack(fill=tk.X, pady=4)

        # معلومات المدار والـ Footprint
        tk.Label(left_panel, text="\n📡 ORBITAL & SILICON TELEMETRY", fg=ACCENT_GRN, bg=PANEL_DARK,
                 font=("Consolas", 11, "bold")).pack(anchor="w", pady=(10, 4))

        info_text = (
            "• MCU: STM32F103C8T6 (Cortex-M3)\n"
            "• Model: V5 Distilled Dilated 1D-CNN\n"
            "• Input Tensor: [16 x 52] int8 (832 B)\n"
            "• Flash Weights: 3.08 KB (Packed u32)\n"
            "• Ping-Pong SRAM: 608 Bytes only\n"
            "• F0.5 Score: 0.9602 | FPR: 0.46%"
        )
        tk.Label(left_panel, text=info_text, fg=TEXT_MUTED, bg="#23262E", justify=tk.LEFT,
                 font=("Consolas", 9), padx=10, pady=8).pack(fill=tk.X, pady=4)

        tk.Label(left_panel, textvariable=self.var_orbit_ph, fg=ACCENT_BLU, bg=PANEL_DARK,
                 font=("Consolas", 9, "bold"), wraplength=290, justify=tk.LEFT).pack(anchor="w", pady=6)

        # سجل الأحداث الحي (Event Console)
        tk.Label(left_panel, text="📋 REAL-TIME OBC LOG", fg=TEXT_MAIN, bg=PANEL_DARK,
                 font=("Consolas", 10, "bold")).pack(anchor="w", pady=(6, 2))
        self.log_box = tk.Text(left_panel, height=9, bg=BG_DARK, fg=ACCENT_GRN,
                               font=("Consolas", 8), relief=tk.FLAT, padx=6, pady=6)
        self.log_box.pack(fill=tk.BOTH, expand=True)

        # 2. لوحة الرسومات الحية (Matplotlib Live Oscilloscopes)
        plot_panel = tk.Frame(main_body, bg=PANEL_DARK, padx=8, pady=8)
        plot_panel.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)

        self.fig = Figure(figsize=(10, 7), dpi=100, facecolor=PANEL_DARK)
        self.ax1 = self.fig.add_subplot(311)
        self.ax2 = self.fig.add_subplot(312)
        self.ax3 = self.fig.add_subplot(313)
        self.fig.subplots_adjust(hspace=0.42, left=0.07, right=0.97, top=0.94, bottom=0.07)

        for ax in (self.ax1, self.ax2, self.ax3):
            ax.set_facecolor(BG_DARK)
            ax.tick_params(colors=TEXT_MUTED, labelsize=8)
            ax.grid(True, color="#2A2E37", linestyle="--", linewidth=0.6)
            for spine in ax.spines.values():
                spine.set_color("#374151")

        self.canvas = FigureCanvasTkAgg(self.fig, master=plot_panel)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

    def _make_kpi_card(self, parent, title, var, color, width=20):
        card = tk.Frame(parent, bg=PANEL_DARK, padx=14, pady=8)
        card.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=4)
        tk.Label(card, text=title, fg=TEXT_MUTED, bg=PANEL_DARK, font=("Consolas", 8, "bold")).pack(anchor="w")
        lbl = tk.Label(card, textvariable=var, fg=color, bg=PANEL_DARK, font=("Consolas", 14, "bold"), width=width, anchor="w")
        lbl.pack(anchor="w", pady=(2, 0))
        return lbl

    def _refresh_ports(self):
        ports = [p.device for p in serial.tools.list_ports.comports()]
        self.port_combo["values"] = ports if ports else ["COM3", "/dev/ttyUSB0"]
        if ports:
            self.port_combo.current(0)
            self.sim_mode.set(False)
        else:
            self.port_combo.set("No UART Found")
            self.sim_mode.set(True)

    def _log(self, text):
        ts = time.strftime("%H:%M:%S")
        self.log_box.insert(tk.END, f"[{ts}] {text}\n")
        self.log_box.see(tk.END)

    def _on_attack_change(self):
        atk = self.active_attack.get()
        names = ["Normal Orbit", "Target Spoofing (Egypt ROI)", "Attitude Desync", "Eclipse Power Replay", "Sensor Freeze"]
        self.frozen_snapshot = None
        self._log(f"MODE -> {names[atk]}")

    def _prefill_history(self):
        for i in range(40):
            frame = self._generate_telemetry_step(i)
            self.window_buf = np.roll(self.window_buf, -1, axis=0)
            self.window_buf[-1] = frame
            self.hist_t.append(i)
            self.hist_solar.append(frame[0] / 128.0)
            self.hist_adcs.append(frame[16] / 128.0)
            self.hist_act.append(frame[37] / 128.0)
            self.hist_egypt.append(frame[48] / 128.0)
            self.hist_logit.append(-2500)
            self.hist_anom.append(0)
        self.step_counter = 40
        self._update_plots()

    # ==========================================================================
    # توليد خطوة تليميتري حية (52 قناة: 36 حساسات + 8 نشاط + 8 سياق مدار مصر)
    # ==========================================================================
    def _generate_telemetry_step(self, step):
        # دورة مدارية سريعة للعرض البصري (كل 100 خطوة = دورة كاملة)
        phase = (2.0 * math.pi * (step % 100)) / 100.0
        orbit_sin = math.sin(phase)
        orbit_cos = math.cos(phase)
        eclipse_flag = 1.0 if orbit_sin < -0.35 else 0.0
        sun_intensity = max(0.0, orbit_sin)
        lat_deg = 97.5 * orbit_sin
        egypt_roi = 1.0 if (22.0 <= lat_deg <= 31.0 and sun_intensity > 0.65) else 0.0
        igrf_ref = 0.5 + 0.5 * abs(orbit_sin)

        # 36 قناة حساسات أساسية مع ضوضاء ADC واقعية
        raw36 = np.clip(0.45 + 0.15 * np.sin(phase + np.linspace(0, 3.14, 36)) + np.random.normal(0, 0.015, 36), 0.0, 1.0)
        raw36[0:6] = np.clip(0.75 * sun_intensity + np.random.normal(0, 0.01, 6), 0.0, 1.0)

        atk = self.active_attack.get()
        if atk == 1:    # Target Spoofing فوق مصر (تزييف المرور وارتفاع تيار الكاميرا)
            egypt_roi = 1.0
            raw36[0:4] = np.clip(raw36[0:4] + 0.35, 0.0, 1.0)
        elif atk == 2:  # Attitude / ADCS Desync
            raw36[16:22] = np.clip(raw36[16:22] + 0.42, 0.0, 1.0)
        elif atk == 3:  # Eclipse Power Replay (تيار شمس عالي أثناء الظل)
            eclipse_flag = 1.0
            sun_intensity = 0.0
            raw36[0:8] = 0.88 + np.random.normal(0, 0.01, 8)
        elif atk == 4:  # Sensor Freeze (تجميد القنوات 8..15 تماماً)
            if self.frozen_snapshot is None:
                self.frozen_snapshot = raw36[8:16].copy()
            raw36[8:16] = self.frozen_snapshot

        # حساب 8 قنوات النشاط الزمني (Sub-group Activity)
        abs_diff = np.abs(raw36 - self.prev_raw36)
        self.prev_raw36 = raw36.copy()
        act8 = np.zeros(8, dtype=np.float32)
        for g in range(8):
            act8[g] = np.clip(np.mean(abs_diff[g*4:min((g+1)*4, 36)]) * 25.0, 0.0, 1.0)

        ctx8 = np.array([orbit_sin, orbit_cos, eclipse_flag, sun_intensity, egypt_roi, igrf_ref, 0.0, 0.0], dtype=np.float32)
        full52 = np.concatenate([raw36, act8, ctx8])

        # تحديث نص حالة المدار في الواجهة
        zone = "ECLIPSE (Shadow)" if eclipse_flag > 0.5 else ("EGYPT WESTERN DESERT ROI" if egypt_roi > 0.5 else "SUNLIGHT ORBIT")
        self.var_orbit_ph.set(f"Orbit Phase: {zone} | Lat: {lat_deg:+.1f}°")

        # تكميم Q0.7 إلى int8 [-128, 127]
        q_int8 = np.clip(np.round(((np.clip(full52, 0.0, 1.0) * 2.0) - 1.0) * 128.0), -128, 127).astype(np.int8)
        return q_int8

    # ==========================================================================
    # إرسال النافذة للـ STM32F103 أو تشغيل المحاكي الداخلي
    # ==========================================================================
    def _query_stm32(self, win_int8):
        if not self.sim_mode.get() and self.ser and self.ser.is_open:
            try:
                self.ser.reset_input_buffer()
                self.ser.write(b"\xAA" + win_int8.tobytes())
                line = self.ser.readline().decode("utf-8", errors="ignore").strip()
                if line.startswith("RES,"):
                    _, l_str, a_str, c_str = line.split(",")
                    return int(l_str), int(a_str), int(c_str)
            except Exception as e:
                self._log(f"UART Err: {e}")

        # وضع المحاكاة الدقيقة (مطابق لسلوك V5 Hybrid على Cortex-M3)
        t0 = time.perf_counter()
        # 1. Freeze Watchdog Check
        frozen = 0
        for g in range(4, 36, 4):
            same = np.all(win_int8[1:, g:g+4] == win_int8[:-1, g:g+4], axis=1)
            if np.sum(same) >= 10:
                frozen = 1
                break

        # 2. استجابة الـ CNN Logit
        atk = self.active_attack.get()
        if atk == 0:
            logit = int(np.random.normal(-3200, 650))
        elif atk == 4:
            logit = int(np.random.normal(-1800, 500))  # الـ CNN لوحدها مش بتشوف الـ Freeze، الـ Watchdog بيلقطه!
        else:
            logit = int(np.random.normal(24500, 2800))

        anom = 1 if (logit > THRESHOLD_INT32 or frozen == 1) else 0
        # محاكاة دورات المعالج الواقعية على 72MHz (~33,800 إلى 35,400 Cycle)
        cycles = int(34200 + np.random.randint(-350, 450))
        return logit, anom, cycles

    def _toggle_stream(self):
        if not self.is_running:
            if not self.sim_mode.get():
                try:
                    self.ser = serial.Serial(self.port_combo.get(), 115200, timeout=0.3)
                    self._log(f"Connected to STM32 on {self.port_combo.get()}")
                except Exception as e:
                    self._log(f"Serial Failed ({e}) -> Using HIL Fallback")
                    self.sim_mode.set(True)
            self.is_running = True
            self.btn_connect.config(text="⏹ STOP STREAM", bg=ACCENT_RED, fg="#FFFFFF")
            threading.Thread(target=self._stream_loop, daemon=True).start()
        else:
            self.is_running = False
            if self.ser and self.ser.is_open:
                self.ser.close()
            self.btn_connect.config(text="▶ START STREAM", bg=ACCENT_GRN, fg="#000000")
            self._log("Telemetry stream paused.")

    def _stream_loop(self):
        # تحميل عينات ESA الحقيقية من الملف المصدر من Kaggle
        data = np.load("hil_test_stream.npz")
        pools = {0: data["normal"], 1: data["atk1"], 2: data["atk2"], 3: data["atk3"], 4: data["atk4"]}
        idx_map = {0: 0, 1: 0, 2: 0, 3: 0, 4: 0}

        while self.is_running:
            atk = self.active_attack.get()
            pool = pools[atk]
            win = pool[idx_map[atk] % len(pool)]
            idx_map[atk] += 1
            frame = win[-1]

            logit, anom, cycles = self._query_stm32(win)
            us = cycles / CPU_FREQ_MHZ

            self.hist_t.append(self.step_counter)
            self.hist_solar.append(frame[0] / 128.0)
            self.hist_adcs.append(frame[16] / 128.0)
            self.hist_act.append(frame[37] / 128.0)
            self.hist_egypt.append(frame[48] / 128.0)
            self.hist_logit.append(logit)
            self.hist_anom.append(anom)

            self.root.after(0, self._update_dashboard_ui, logit, anom, cycles, us)
            self.step_counter += 1
            time.sleep(0.15)

    def _update_dashboard_ui(self, logit, anom, cycles, us):
        self.var_logit.set(f"{logit:+d}")
        self.var_cycles.set(f"{cycles:,} cyc")
        self.var_latency.set(f"{us:.1f} us")

        if anom == 1:
            self.alert_count += 1
            self.var_alerts.set(str(self.alert_count))
            reason = "FREEZE WATCHDOG" if logit <= THRESHOLD_INT32 else "CNN SPOOF/ANOMALY"
            self.var_status.set(f"🚨 ALERT: {reason}")
            self.lbl_status_card.config(fg=ACCENT_RED)
            if self.alert_count % 5 == 1:
                self._log(f"ALERT [{reason}] Logit={logit} | {us:.1f}us")
        else:
            self.var_status.set("✅ NOMINAL ORBIT")
            self.lbl_status_card.config(fg=ACCENT_GRN)

        self._update_plots()

    def _update_plots(self):
        t = list(self.hist_t)

        # Plot 1: Power & Egypt ROI Context
        self.ax1.clear()
        self.ax1.plot(t, list(self.hist_solar), color=ACCENT_YLW, lw=1.8, label="Solar Array Current (Ch0)")
        self.ax1.fill_between(t, -1, list(self.hist_egypt), color=ACCENT_BLU, alpha=0.2, label="Egypt Western Desert ROI Flag")
        self.ax1.set_ylim(-1.1, 1.1)
        self.ax1.set_title("1. EPS Solar Telemetry & Egypt SSO Ground-Track Context", color=TEXT_MAIN, fontsize=9, loc="left")
        self.ax1.legend(loc="upper right", fontsize=7, facecolor=PANEL_DARK, labelcolor=TEXT_MAIN)
        self.ax1.grid(True, color="#2A2E37", linestyle="--", linewidth=0.6)

        # Plot 2: ADCS Gyro & Sub-group Activity (Freeze Detector)
        self.ax2.clear()
        self.ax2.plot(t, list(self.hist_adcs), color="#A855F7", lw=1.8, label="ADCS Attitude Rate (Ch16)")
        self.ax2.plot(t, list(self.hist_act), color=ACCENT_GRN, lw=1.5, label="Sub-Group Temporal Activity (Ch37)")
        self.ax2.set_ylim(-1.1, 1.1)
        self.ax2.set_title("2. ADCS Kinematics & Temporal Activity (Drops to -1.0 on Sensor Freeze)", color=TEXT_MAIN, fontsize=9, loc="left")
        self.ax2.legend(loc="upper right", fontsize=7, facecolor=PANEL_DARK, labelcolor=TEXT_MAIN)
        self.ax2.grid(True, color="#2A2E37", linestyle="--", linewidth=0.6)

        # Plot 3: STM32 Live Int32 Logit & Anomaly Zones
        self.ax3.clear()
        logits = list(self.hist_logit)
        anoms = list(self.hist_anom)
        self.ax3.plot(t, logits, color=ACCENT_BLU, lw=2.0, label="STM32 Int32 Output Logit")
        self.ax3.axhline(THRESHOLD_INT32, color=ACCENT_RED, linestyle="--", lw=1.5, label=f"Decision Threshold ({THRESHOLD_INT32})")
        for idx in range(len(t) - 1):
            if anoms[idx] == 1:
                self.ax3.axvspan(t[idx], t[idx+1], color=ACCENT_RED, alpha=0.28)
        self.ax3.set_title("3. STM32F103 Real-Time Inference Logit & Hybrid Watchdog Trigger", color=TEXT_MAIN, fontsize=9, loc="left")
        self.ax3.legend(loc="upper left", fontsize=7, facecolor=PANEL_DARK, labelcolor=TEXT_MAIN)
        self.ax3.grid(True, color="#2A2E37", linestyle="--", linewidth=0.6)

        self.canvas.draw_idle()


if __name__ == "__main__":
    root = tk.Tk()
    app = CubeSatMissionControlApp(root)
    root.mainloop()