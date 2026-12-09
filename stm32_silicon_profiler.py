import time
import numpy as np
import serial
import serial.tools.list_ports
import tkinter as tk
from tkinter import ttk, messagebox
import matplotlib
matplotlib.use("TkAgg")
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from sklearn.metrics import fbeta_score, confusion_matrix, roc_auc_score, precision_score, recall_score

BG_DARK    = "#121316"
PANEL_DARK = "#1B1D23"
ACCENT_GRN = "#B6F214"
ACCENT_BLU = "#38BDF8"
ACCENT_RED = "#EF4444"
ACCENT_YLW = "#F59E0B"
TEXT_MAIN  = "#F3F4F6"
TEXT_MUTED = "#9CA3AF"
CPU_MHZ    = 72.0


class STM32SiliconProfilerApp:
    def __init__(self, root):
        self.root = root
        self.root.title("STM32F103C8T6 Silicon Profiler & Exhaustive HIL Validation Suite")
        self.root.geometry("1420x860")
        self.root.configure(bg=BG_DARK)

        self.dataset = None
        self.is_running = False
        self.sample_limit = tk.IntVar(value=1000)  # 0 = All 3744 samples
        self.threshold_var = tk.IntVar(value=12350)

        self._build_ui()
        self._refresh_ports()
        self._load_dataset()

    def _build_ui(self):
        # الشريط العلوي للتحكم في الاختبار
        top = tk.Frame(self.root, bg=PANEL_DARK, padx=14, pady=10)
        top.pack(fill=tk.X, padx=10, pady=(10, 6))

        tk.Label(top, text="🔬 STM32F103 SILICON PROFILER // BATCH HIL BENCHMARK",
                 fg=ACCENT_GRN, bg=PANEL_DARK, font=("Consolas", 13, "bold")).pack(side=tk.LEFT)

        ctrl = tk.Frame(top, bg=PANEL_DARK)
        ctrl.pack(side=tk.RIGHT)

        tk.Label(ctrl, text="Samples:", fg=TEXT_MUTED, bg=PANEL_DARK, font=("Segoe UI", 9)).pack(side=tk.LEFT, padx=(0, 4))
        for lbl, val in [("500", 500), ("1000", 1000), ("ALL (3744)", 0)]:
            tk.Radiobutton(ctrl, text=lbl, variable=self.sample_limit, value=val,
                           fg=TEXT_MAIN, bg="#252830", selectcolor=BG_DARK, indicatoron=0,
                           font=("Consolas", 9), padx=8, pady=3).pack(side=tk.LEFT, padx=2)

        tk.Label(ctrl, text="COM:", fg=TEXT_MUTED, bg=PANEL_DARK, font=("Segoe UI", 9)).pack(side=tk.LEFT, padx=(10, 4))
        self.port_cb = ttk.Combobox(ctrl, width=12, state="readonly")
        self.port_cb.pack(side=tk.LEFT, padx=4)

        self.btn_run = tk.Button(ctrl, text="▶ RUN HARDWARE BENCHMARK", command=self._start_benchmark,
                                 bg=ACCENT_GRN, fg="#000000", font=("Segoe UI", 10, "bold"),
                                 relief=tk.FLAT, padx=14, pady=4)
        self.btn_run.pack(side=tk.LEFT, padx=8)

        # شريط التقدم (Progress Bar)
        prog_frame = tk.Frame(self.root, bg=BG_DARK)
        prog_frame.pack(fill=tk.X, padx=10, pady=2)
        self.progress = ttk.Progressbar(prog_frame, orient="horizontal", mode="determinate")
        self.progress.pack(fill=tk.X, side=tk.LEFT, expand=True, padx=(0, 10))
        self.lbl_prog = tk.Label(prog_frame, text="Ready (Load full_esa_test_set.npz)", fg=ACCENT_BLU, bg=BG_DARK, font=("Consolas", 9))
        self.lbl_prog.pack(side=tk.RIGHT)

        # بطاقات ملخص النتائج (KPI Summary)
        kpi = tk.Frame(self.root, bg=BG_DARK)
        kpi.pack(fill=tk.X, padx=10, pady=4)
        self.v_parity  = self._card(kpi, "BIT-EXACT PARITY (PyTorch=STM32)", "-- %", ACCENT_GRN)
        self.v_f05     = self._card(kpi, "HARDWARE ESA-ADB F0.5 / F1", "-- / --", ACCENT_BLU)
        self.v_fpr     = self._card(kpi, "FALSE POSITIVE RATE (FPR)", "-- %", ACCENT_RED)
        self.v_cycles  = self._card(kpi, "DWT CYCLES (MIN / AVG / MAX)", "-- / -- / --", ACCENT_YLW)
        self.v_latency = self._card(kpi, "EXECUTION TIME & CPU LOAD", "-- us | --%", TEXT_MAIN)

        # منطقة الرسومات والتحليل (6 Charts)
        plot_wrap = tk.Frame(self.root, bg=PANEL_DARK, padx=6, pady=6)
        plot_wrap.pack(fill=tk.BOTH, expand=True, padx=10, pady=(4, 10))

        self.fig = Figure(figsize=(14, 7.5), dpi=105, facecolor=PANEL_DARK)
        self.canvas = FigureCanvasTkAgg(self.fig, master=plot_wrap)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

    def _card(self, parent, title, init_val, col):
        f = tk.Frame(parent, bg=PANEL_DARK, padx=12, pady=7)
        f.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=3)
        tk.Label(f, text=title, fg=TEXT_MUTED, bg=PANEL_DARK, font=("Consolas", 8, "bold")).pack(anchor="w")
        v = tk.StringVar(value=init_val)
        tk.Label(f, textvariable=v, fg=col, bg=PANEL_DARK, font=("Consolas", 12, "bold")).pack(anchor="w", pady=(2, 0))
        return v

    def _refresh_ports(self):
        ports = [p.device for p in serial.tools.list_ports.comports()]
        self.port_cb["values"] = ports if ports else ["COM6"]
        if ports:
            self.port_cb.current(0)

    def _load_dataset(self):
        try:
            self.dataset = np.load("full_esa_test_set.npz")
            n = len(self.dataset["X_test"])
            self.lbl_prog.config(text=f"Loaded {n} ESA-Mission1 Test Windows | Ready")
        except Exception as e:
            self.lbl_prog.config(text=f"Missing 'full_esa_test_set.npz' ({e})")

    def _start_benchmark(self):
        if self.dataset is None:
            messagebox.showerror("Missing File", "ضع ملف full_esa_test_set.npz في نفس مجلد السكربت أولاً!")
            return
        if self.is_running:
            return

        port = self.port_cb.get()
        try:
            ser = serial.Serial(port, 115200, timeout=0.5)
            time.sleep(0.2)
            ser.reset_input_buffer()
        except Exception as e:
            messagebox.showerror("Serial Error", f"تعذر فتح المنفذ {port}:\n{e}")
            return

        self.is_running = True
        self.btn_run.config(state=tk.DISABLED, text="⏳ PROFILING STM32...")
        self.root.update()

        X_all = self.dataset["X_test"]
        y_all = self.dataset["y_test"]
        t_all = self.dataset["test_types"]
        exp_all = self.dataset["expected_logits"]

        limit = self.sample_limit.get()
        N = len(X_all) if limit == 0 else min(limit, len(X_all))
        self.progress["maximum"] = N

        hw_logits = np.zeros(N, dtype=np.int32)
        hw_preds  = np.zeros(N, dtype=np.int32)
        hw_cycles = np.zeros(N, dtype=np.uint32)

        t_start = time.perf_counter()
        for i in range(N):
            ser.write(b"\xAA" + X_all[i].tobytes())
            line = ser.readline().decode("utf-8", errors="ignore").strip()
            if line.startswith("RES,"):
                _, l_s, a_s, c_s = line.split(",")
                hw_logits[i] = int(l_s)
                hw_preds[i]  = int(a_s)
                hw_cycles[i] = int(c_s)

            if (i + 1) % 25 == 0 or (i + 1) == N:
                self.progress["value"] = i + 1
                elapsed = time.perf_counter() - t_start
                sps = (i + 1) / max(elapsed, 1e-5)
                self.lbl_prog.config(text=f"Tested {i+1}/{N} windows on STM32 ({sps:.1f} win/sec)...")
                self.root.update()

        ser.close()
        self.is_running = False
        self.btn_run.config(state=tk.NORMAL, text="▶ RUN HARDWARE BENCHMARK")
        self._analyze_and_plot(y_all[:N], t_all[:N], exp_all[:N], hw_logits, hw_preds, hw_cycles)

    def _analyze_and_plot(self, y_true, atk_types, exp_logits, hw_logits, hw_preds, hw_cycles):
        # 1. حساب التطابق والسرعة والدقة الفعلية على السيليكون
        bit_exact_pct = np.mean(hw_logits == exp_logits) * 100.0
        max_logit_err = np.max(np.abs(hw_logits - exp_logits))

        cm = confusion_matrix(y_true, hw_preds, labels=[0, 1])
        tn, fp, fn, tp = cm.ravel()
        f05 = fbeta_score(y_true, hw_preds, beta=0.5, zero_division=0)
        f1  = fbeta_score(y_true, hw_preds, beta=1.0, zero_division=0)
        fpr = fp / (fp + tn + 1e-8) * 100.0
        auc = roc_auc_score(y_true, hw_logits) if len(np.unique(y_true)) > 1 else 0.0

        valid_cyc = hw_cycles[hw_cycles > 0]
        c_min, c_avg, c_max = np.min(valid_cyc), np.mean(valid_cyc), np.max(valid_cyc)
        us_avg = c_avg / CPU_MHZ
        # في مدار 0.1Hz (كل 10 ثواني = 10,000,000 us)، نسبة إشغال المعالج:
        cpu_util = (us_avg / 10_000_000.0) * 100.0

        self.v_parity.set(f"{bit_exact_pct:.2f}% (MaxDiff:{max_logit_err})")
        self.v_f05.set(f"F0.5:{f05:.4f} | F1:{f1:.4f}")
        self.v_fpr.set(f"{fpr:.2f}% ({fp}/{fp+tn})")
        self.v_cycles.set(f"{c_min:,} / {int(c_avg):,} / {c_max:,}")
        self.v_latency.set(f"{us_avg:.1f} us | CPU:{cpu_util:.4f}%")

        # 2. رسم لوحة التحليل الهندسي (6 Plots) وحفظها كصورة للتخرج
        self.fig.clear()
        axes = self.fig.subplots(2, 3)
        self.fig.subplots_adjust(hspace=0.38, wspace=0.28, left=0.06, right=0.97, top=0.90, bottom=0.08)
        self.fig.suptitle(f"STM32F103C8T6 Hardware Benchmark Report (N={len(y_true)} Windows | Parity={bit_exact_pct:.2f}% | Avg={us_avg:.1f} us)",
                          color=ACCENT_GRN, fontsize=13, fontweight="bold")

        for ax in axes.flat:
            ax.set_facecolor(BG_DARK)
            ax.tick_params(colors=TEXT_MUTED, labelsize=8)
            for s in ax.spines.values():
                s.set_color("#374151")

        # (1) Hardware Confusion Matrix
        ax = axes[0, 0]
        ax.imshow(cm, cmap="Blues")
        for r in range(2):
            for c in range(2):
                pct = cm[r, c] / max(cm[r].sum(), 1) * 100
                ax.text(c, r, f"{cm[r,c]}\n({pct:.1f}%)", ha="center", va="center",
                        color="white" if cm[r, c] > cm.max()*0.5 else "black", fontweight="bold", fontsize=10)
        ax.set_xticks([0, 1]); ax.set_xticklabels(["Pred Normal", "Pred Anomaly"])
        ax.set_yticks([0, 1]); ax.set_yticklabels(["True Normal", "True Anomaly"])
        ax.set_title(f"1. STM32 Confusion Matrix (FPR={fpr:.2f}%)", color=TEXT_MAIN, fontsize=9.5)

        # (2) DWT Hardware Clock Cycles Histogram
        ax = axes[0, 1]
        ax.hist(valid_cyc, bins=30, color=ACCENT_YLW, alpha=0.85, edgecolor="black")
        ax.axvline(c_avg, color=ACCENT_RED, linestyle="--", lw=1.8, label=f"Mean: {int(c_avg):,} cyc ({us_avg:.1f} us)")
        ax.set_title("2. Real Silicon Execution Time (DWT Cycles)", color=TEXT_MAIN, fontsize=9.5)
        ax.set_xlabel("Clock Cycles @ 72 MHz", color=TEXT_MUTED, fontsize=8)
        ax.legend(fontsize=8, facecolor=PANEL_DARK, labelcolor=TEXT_MAIN)

        # (3) Bit-Exact Scatter: Python Expected Logit vs STM32 Actual Logit
        ax = axes[0, 2]
        ax.scatter(exp_logits, hw_logits, s=8, alpha=0.5, color=ACCENT_BLU)
        mn, mx = min(exp_logits.min(), hw_logits.min()), max(exp_logits.max(), hw_logits.max())
        ax.plot([mn, mx], [mn, mx], "r--", lw=1.2, label="Ideal y = x (100% Parity)")
        ax.set_title(f"3. Bit-Exact Parity Check ({bit_exact_pct:.2f}% Exact)", color=TEXT_MAIN, fontsize=9.5)
        ax.set_xlabel("Python Bit-Exact Reference", color=TEXT_MUTED, fontsize=8)
        ax.set_ylabel("STM32F103 Output Logit", color=TEXT_MUTED, fontsize=8)
        ax.legend(fontsize=8, facecolor=PANEL_DARK, labelcolor=TEXT_MAIN)

        # (4) Per-Scenario Detection Recall on Real Hardware
        ax = axes[1, 0]
        atk_map = {1: "Target\nSpoof", 2: "ADCS\nDesync", 3: "Eclipse\nReplay", 4: "Sensor\nFreeze"}
        lbls, recs = [], []
        for k, name in atk_map.items():
            m = (atk_types == k)
            if np.sum(m) > 0:
                lbls.append(name)
                recs.append(np.mean(hw_preds[m] == 1) * 100.0)
        bars = ax.bar(lbls, recs, color=["#2EC4B6", "#3A86FF", "#FFBE0B", "#FB5607"])
        ax.set_ylim(0, 115)
        ax.set_title("4. STM32 Detection Recall per Attack (%)", color=TEXT_MAIN, fontsize=9.5)
        for b, v in zip(bars, recs):
            ax.text(b.get_x() + b.get_width()/2, v + 2, f"{v:.1f}%", ha="center", color=TEXT_MAIN, fontsize=8.5, fontweight="bold")

        # (5) Logit Distribution on Silicon
        ax = axes[1, 1]
        ax.hist(hw_logits[y_true == 0], bins=40, alpha=0.65, color=ACCENT_BLU, label="Normal", density=True)
        ax.hist(hw_logits[y_true == 1], bins=40, alpha=0.65, color=ACCENT_RED, label="Anomaly", density=True)
        ax.axvline(self.threshold_var.get(), color=ACCENT_GRN, linestyle="--", lw=1.5, label=f"TH={self.threshold_var.get()}")
        ax.set_title(f"5. Hardware Logit Separation (AUC={auc:.4f})", color=TEXT_MAIN, fontsize=9.5)
        ax.legend(fontsize=8, facecolor=PANEL_DARK, labelcolor=TEXT_MAIN)

        # (6) Execution Cycles Stability Across Windows (Jitter Analysis)
        ax = axes[1, 2]
        ax.plot(valid_cyc, color=ACCENT_GRN, lw=0.8, alpha=0.85)
        ax.set_ylim(c_min * 0.9, c_max * 1.1)
        ax.set_title(f"6. Determinism / Jitter (Jitter={c_max - c_min} cyc)", color=TEXT_MAIN, fontsize=9.5)
        ax.set_xlabel("Test Window Index", color=TEXT_MUTED, fontsize=8)
        ax.set_ylabel("Cycles", color=TEXT_MUTED, fontsize=8)

        self.canvas.draw()
        self.fig.savefig("stm32_hardware_benchmark.png", dpi=200, bbox_inches="tight")
        self.lbl_prog.config(text=f"DONE! Saved 'stm32_hardware_benchmark.png' | Parity={bit_exact_pct:.2f}% | Avg={int(c_avg):,} cyc")


if __name__ == "__main__":
    root = tk.Tk()
    app = STM32SiliconProfilerApp(root)
    root.mainloop()