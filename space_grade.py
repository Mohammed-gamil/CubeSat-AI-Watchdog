import time
import numpy as np
import serial
import serial.tools.list_ports
import matplotlib.pyplot as plt
from sklearn.metrics import fbeta_score, confusion_matrix

CPU_MHZ = 72.0


def extract_events(labels):
    """تجميع النوافذ المتتالية إلى أحداث هجوم حقيقية وفق معيار ESA-ADB"""
    events = []
    in_evt = False
    start = 0
    for i, val in enumerate(labels):
        if val == 1 and not in_evt:
            in_evt = True
            start = i
        elif val == 0 and in_evt:
            in_evt = False
            events.append((start, i - 1))
    if in_evt:
        events.append((start, len(labels) - 1))
    return events


def run_space_grade_audit():
    ports = [p.device for p in serial.tools.list_ports.comports()]
    if not ports:
        print("No STM32 UART port found!")
        return
    port = ports[0]

    data = np.load("full_esa_test_set.npz")
    X_all = data["X_test"]
    y_all = data["y_test"]
    t_all = data["test_types"]
    N = len(X_all)

    print(f"[1/3] Connecting to STM32F103 on {port} (115200 baud)...")
    ser = serial.Serial(port, 115200, timeout=0.5)
    time.sleep(0.2)
    ser.reset_input_buffer()
    ser.write(b"\xBB")  # Reset FDIR state & initialize Hardware CRC-32
    time.sleep(0.05)

    hw_logits = np.zeros(N, dtype=np.int32)
    fdir_states = np.zeros(N, dtype=np.uint8)
    raw_dets = np.zeros(N, dtype=np.uint8)
    hw_cycles = np.zeros(N, dtype=np.uint32)

    print(f"[2/3] Streaming {N} sequential orbital windows through Space-Grade 3-Tier FDIR...")
    t0 = time.perf_counter()
    for i in range(N):
        ser.write(b"\xAA" + X_all[i].tobytes())
        line = ser.readline().decode("utf-8", errors="ignore").strip()
        if line.startswith("RES,"):
            _, l_s, st_s, raw_s, cyc_s = line.split(",")
            hw_logits[i] = int(l_s)
            fdir_states[i] = int(st_s)
            raw_dets[i] = int(raw_s)
            hw_cycles[i] = int(cyc_s)
        if (i + 1) % 500 == 0 or (i + 1) == N:
            print(f"      Processed {i+1}/{N} windows...")
    ser.close()
    elapsed = time.perf_counter() - t0

    # ==========================================================================
    # 3. التحليل الفضائي (Window-Level vs Event-Level ESA-ADB Metrics)
    # ==========================================================================
    mem_corrupt_count = int(np.sum(fdir_states == 2))
    confirmed_preds = (fdir_states == 1).astype(int)

    # أ) مقارنة الـ False Positives قبل وبعد الـ Persistence Filter
    cm_raw = confusion_matrix(y_all, raw_dets, labels=[0, 1])
    tn_r, fp_r, fn_r, tp_r = cm_raw.ravel()

    cm_fdir = confusion_matrix(y_all, confirmed_preds, labels=[0, 1])
    tn_f, fp_f, fn_f, tp_f = cm_fdir.ravel()

    fpr_raw = fp_r / (fp_r + tn_r) * 100.0
    fpr_fdir = fp_f / (fp_f + tn_f) * 100.0
    f05_fdir = fbeta_score(y_all, confirmed_preds, beta=0.5)

    # ب) حساب أداء اكتشاف الأحداث (Event-Level Recall & Detection Delay)
    gt_events = extract_events(y_all)
    detected_events = 0
    detection_delays = []
    for (s, e) in gt_events:
        hits = np.where(confirmed_preds[s:e+1] == 1)[0]
        if len(hits) > 0:
            detected_events += 1
            detection_delays.append(int(hits[0]))

    # حساب عدد الإنذارات الكاذبة المستقلة (False Alarm Events)
    pred_events = extract_events(confirmed_preds)
    false_alarm_events = sum(1 for (s, e) in pred_events if np.sum(y_all[s:e+1]) == 0)

    valid_cyc = hw_cycles[hw_cycles > 0]
    avg_cyc = np.mean(valid_cyc)
    avg_us = avg_cyc / CPU_MHZ

    print("\n" + "=" * 72)
    print("SPACE-GRADE 3-TIER FDIR SILICON AUDIT REPORT (STM32F103C8T6)")
    print("=" * 72)
    print(f"SEU Radiation CRC-32 & Canary Status : {'PASSED (0 Corruptions)' if mem_corrupt_count == 0 else 'FAULT!'}")
    print(f"Total Execution Time (N={N})       : {elapsed:.2f} s | Avg Latency: {avg_us:.1f} us ({int(avg_cyc):,} cyc)")
    print("-" * 72)
    print(f"Window FPR (Raw Tier-1+2)            : {fpr_raw:.3f}% ({fp_r}/{tn_r+fp_r} windows)")
    print(f"Window FPR (Space-Grade Tier-3 FDIR) : {fpr_fdir:.3f}% ({fp_f}/{tn_f+fp_f} windows)")
    print(f"Space-Grade F0.5-Score               : {f05_fdir:.4f}")
    print("-" * 72)
    print(f"ESA-ADB Event-Level Recall           : {detected_events}/{len(gt_events)} events ({detected_events/max(len(gt_events),1)*100:.1f}%)")
    print(f"Mission False Alarm Events           : {false_alarm_events} false alarms across entire orbit")
    print(f"Mean Event Detection Delay           : {np.mean(detection_delays):.2f} steps (after persistence)")
    print("=" * 72)

    # رسم مقارنة بصرية (Before vs After Space-Grade FDIR)
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    fig.suptitle("STM32F103 Space-Grade 3-Tier FDIR Verification (SEU CRC32 + Stuck-At Guard + Persistence)",
                 fontsize=13, fontweight="bold")

    # 1. Confusion Matrix بعد الـ Persistence Filter
    axes[0].imshow(cm_fdir, cmap="Greens")
    for r in range(2):
        for c in range(2):
            pct = cm_fdir[r, c] / cm_fdir[r].sum() * 100
            axes[0].text(c, r, f"{cm_fdir[r,c]}\n({pct:.2f}%)", ha="center", va="center",
                         color="white" if cm_fdir[r, c] > cm_fdir.max()*0.5 else "black", fontweight="bold", fontsize=11)
    axes[0].set_xticks([0, 1]); axes[0].set_xticklabels(["Nominal", "FDIR Fault"])
    axes[0].set_yticks([0, 1]); axes[0].set_yticklabels(["True Normal", "True Anomaly"])
    axes[0].set_title(f"Space-Grade FDIR Matrix (FPR = {fpr_fdir:.2f}%)")

    # 2. Per-Scenario Recall (Raw vs Space-Grade)
    atk_map = {1: "Target Spoof", 2: "ADCS Desync", 3: "Eclipse Replay", 4: "Sensor Freeze"}
    names, rec_raw, rec_fdir = [], [], []
    for k, nm in atk_map.items():
        m = (t_all == k)
        if np.sum(m) > 0:
            names.append(nm)
            rec_raw.append(np.mean(raw_dets[m] == 1) * 100.0)
            rec_fdir.append(np.mean(confirmed_preds[m] == 1) * 100.0)
    x = np.arange(len(names))
    axes[1].bar(x - 0.18, rec_raw, width=0.35, label="Raw Tier-1+2", color="#38BDF8")
    axes[1].bar(x + 0.18, rec_fdir, width=0.35, label="Confirmed FDIR", color="#22C55E")
    axes[1].set_xticks(x); axes[1].set_xticklabels(names, rotation=15)
    axes[1].set_ylim(0, 115)
    axes[1].set_ylabel("Recall (%)")
    axes[1].set_title("Attack Scenario Recall (Tier-1 Freeze Upgrade)")
    axes[1].legend()

    # 3. False Alarms Reduction (Raw vs Space-Grade)
    axes[2].bar(["Raw CNN+Guard\n(Single Window)", "Space-Grade FDIR\n(3-of-3 Persistence)"],
                [fp_r, fp_f], color=["#EF4444", "#10B981"], width=0.45)
    axes[2].set_ylabel("False Positive Windows (out of 2,805)")
    axes[2].set_title(f"False Alarm Suppression ({fp_r} -> {fp_f})")
    for idx, val in enumerate([fp_r, fp_f]):
        axes[2].text(idx, val + 0.5, str(val), ha="center", fontweight="bold", fontsize=11)

    plt.tight_layout()
    plt.savefig("stm32_space_grade_audit.png", dpi=200)
    plt.show()
    print("[SAVED] Saved 'stm32_space_grade_audit.png'!")


if __name__ == "__main__":
    run_space_grade_audit()