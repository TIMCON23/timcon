import pandas as pd
import numpy as np
import requests
import io
from numpy.lib.stride_tricks import sliding_window_view

# Завантаження даних
url = "https://raw.githubusercontent.com/numenta/NAB/master/data/realKnownCause/machine_temperature_system_failure.csv"
df = pd.read_csv(io.StringIO(requests.get(url).text))

timestamps_str = df["timestamp"].values
data = df["value"].values.astype(np.float64)
t = np.arange(len(data))
ts_dt = pd.to_datetime(timestamps_str)

print("=" * 80)
print("АНАЛІЗ ВІДПОВІДНОСТІ ВИЯВЛЕНИХ АНОМАЛІЙ ТА GROUND-TRUTH ПОДІЙ")
print("=" * 80)

print(f"\nЗагальна кількість точок: {len(data)}")
print(f"Індексний діапазон: 0-{len(data)-1}")
print(f"Часовий період: {timestamps_str[0]} — {timestamps_str[-1]}")

# Ground-truth події
gt_timestamps = [
    "2013-12-11 06:00:00",
    "2013-12-16 17:25:00",
    "2014-01-28 13:55:00",
    "2014-02-08 14:30:00"
]

print("\n" + "=" * 80)
print("GROUND-TRUTH ПОДІЇ ТА Х ІНДЕКСИ:")
print("=" * 80)

gt_indices = []
for i, ts_str in enumerate(gt_timestamps, 1):
    target = pd.to_datetime(ts_str)
    idx = np.argmin(np.abs(ts_dt - target))
    gt_indices.append(idx)
    print(f"\nПодія #{i}: {ts_str}")
    print(f"  Індекс в масиві: {idx}")
    print(f"  Температура: {data[idx]:.2f}°C")
    print(f"  Часова мітка в даних: {timestamps_str[idx]}")
    tolerance_window = 120
    print(f"  Допустимий діапазон (±{tolerance_window} точок): [{max(0, idx-tolerance_window)}, {min(len(data)-1, idx+tolerance_window)}]")

gt_indices = np.array(gt_indices)

# Обчислення фрактальних порогів
n_window = 100
mu_t = pd.Series(data).rolling(window=n_window, min_periods=1).mean().values
sigma_0 = np.std(data[:n_window])

def dfa_hurst_full(series, window=n_window, step=5):
    N = len(series)
    indices = list(range(window, N, step))
    if indices[-1] != N - 1:
        indices.append(N - 1)

    H_sparse = np.full(len(indices), 0.5, dtype=np.float64)

    for pos, i in enumerate(indices):
        sub = series[i - window:i]
        Y = np.cumsum(sub - np.mean(sub))
        scales = np.unique(np.floor(np.logspace(np.log10(10), np.log10(max(len(sub)//4, 11)), 12)).astype(int))
        scales = scales[scales >= 10]

        F_vals = []
        valid_scales = []
        for n in scales:
            segments = sliding_window_view(Y, window_shape=n)[::n]
            if len(segments) < 2:
                continue
            x = np.arange(n)
            A = np.column_stack([x, np.ones(n)])
            coeffs = np.linalg.lstsq(A, segments.T, rcond=None)[0]
            trends = coeffs[0][:, None] * x + coeffs[1][:, None]
            detrended = segments - trends
            F_vals.append(np.sqrt(np.mean(detrended**2, axis=1)).mean())
            valid_scales.append(n)

        F_vals = np.array(F_vals)
        valid = F_vals > 0
        if np.sum(valid) > 2:
            poly = np.polyfit(np.log(np.array(valid_scales)[valid]), np.log(F_vals[valid]), 1)
            H_sparse[pos] = np.clip(poly[0], 0.1, 0.9)

    H = np.full(N, 0.5, dtype=np.float64)
    H = np.interp(np.arange(N), indices, H_sparse)
    return np.clip(H, 0.1, 0.9)

print("\n⏳ Обчислення DFA...")
H = dfa_hurst_full(data)
print(f"✅ DFA завершено! Середнє H = {H[n_window:].mean():.4f}")

# Фрактальні пороги
exponent = H - 0.5
T_tn_upper = mu_t + 3.0 * sigma_0 * (n_window ** exponent)
T_tn_lower = mu_t - 3.0 * sigma_0 * (n_window ** exponent)

# Виявлення аномалій
anomaly_mask = (data > T_tn_upper) | (data < T_tn_lower)
idx_anom = np.where(anomaly_mask)[0]

print("\n" + "=" * 80)
print("ВИЯВЛЕНІ АНОМАЛІЇ:")
print("=" * 80)
print(f"\nЗагальна кількість виявлених аномалій: {len(idx_anom)}")
print(f"Відсоток аномалій: {len(idx_anom)/len(data)*100:.2f}%")

print("\n" + "=" * 80)
print("ДЕТАЛЬНИЙ АНАЛІЗ ВІДПОВІДНОСТІ:")
print("=" * 80)

tolerance = 120  # ±120 точок (±10 годин)

# Аналіз кожної ground-truth події
print("\n--- Перевірка покриття ground-truth подій ---\n")
for i, (gt_ts, gt_idx) in enumerate(zip(gt_timestamps, gt_indices), 1):
    print(f"\nGround-truth подія #{i}: {gt_ts} (індекс {gt_idx})")
    print(f"  Допустимий діапазон: [{gt_idx - tolerance}, {gt_idx + tolerance}]")
    
    # Знайти виявлені аномалії в цьому діапазоні
    detected_in_range = idx_anom[(idx_anom >= gt_idx - tolerance) & (idx_anom <= gt_idx + tolerance)]
    
    if len(detected_in_range) > 0:
        print(f"  ✅ ВИЯВЛЕНО {len(detected_in_range)} аномалій у цьому діапазоні:")
        for anom_idx in detected_in_range[:10]:  # показати перші 10
            print(f"     - Індекс {anom_idx}, час: {timestamps_str[anom_idx]}, температура: {data[anom_idx]:.2f}°C")
        if len(detected_in_range) > 10:
            print(f"     ... та ще {len(detected_in_range) - 10} аномалій")
    else:
        print(f"  ❌ НЕ ВИЯВЛЕНО жодної аномалії в діапазоні tolerance")
    
    # Показати температуру в цій зоні
    start = max(0, gt_idx - 20)
    end = min(len(data), gt_idx + 20)
    print(f"  Температура в зоні події: [{data[start:end].min():.2f}, {data[start:end].max():.2f}]°C")

# Перевірка хибних спрацьовувань
print("\n" + "=" * 80)
print("АНАЛІЗ ХИБНИХ СПРАЦЬОВУВАНЬ:")
print("=" * 80)

false_positives = []
for anom_idx in idx_anom:
    is_near_gt = any(abs(anom_idx - gt_idx) <= tolerance for gt_idx in gt_indices)
    if not is_near_gt:
        false_positives.append(anom_idx)

print(f"\nХибних спрацьовувань (FP): {len(false_positives)}")
if len(false_positives) > 0:
    print(f"Відсоток хибних спрацьовувань: {len(false_positives)/len(idx_anom)*100:.2f}%")
    print("\nПриклади хибних спрацьовувань:")
    for fp_idx in false_positives[:10]:
        print(f"  - Індекс {fp_idx}, час: {timestamps_str[fp_idx]}, температура: {data[fp_idx]:.2f}°C")
    if len(false_positives) > 10:
        print(f"  ... та ще {len(false_positives) - 10}")

# Розподіл аномалій у часі
print("\n" + "=" * 80)
print("ЧАСОВИЙ РОЗПОДІЛ ВИЯВЛЕНИХ АНОМАЛІЙ:")
print("=" * 80)

# Розбити на сегменти по 3000 точок
segment_size = 3000
n_segments = len(data) // segment_size + 1

print(f"\nСегмент (розмір {segment_size} точок) | Кількість аномалій | Часовий діапазон")
print("-" * 80)
for seg in range(n_segments):
    start = seg * segment_size
    end = min((seg + 1) * segment_size, len(data))
    anom_in_seg = np.sum((idx_anom >= start) & (idx_anom < end))
    time_range = f"{timestamps_str[start]} — {timestamps_str[min(end-1, len(data)-1)]}"
    print(f"Сегмент {seg+1:2d} (індекси {start:5d}-{end:5d}) | {anom_in_seg:18d} | {time_range}")

# Метрики
print("\n" + "=" * 80)
print("МЕТРИКИ ЯКОСТІ ВИЯВЛЕННЯ:")
print("=" * 80)

tp = fp = 0
for d in idx_anom:
    if any(abs(d - g) <= tolerance for g in gt_indices):
        tp += 1
    else:
        fp += 1
fn = sum(1 for g in gt_indices if not any(abs(d - g) <= tolerance for d in idx_anom))
prec = tp / (tp + fp) if (tp + fp) > 0 else 0
rec = tp / (tp + fn) if (tp + fn) > 0 else 0
f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0

print(f"\nTrue Positives (TP):  {tp}")
print(f"False Positives (FP): {fp}")
print(f"False Negatives (FN): {fn}")
print(f"\nPrecision: {prec:.4f} ({prec*100:.2f}%)")
print(f"Recall:    {rec:.4f} ({rec*100:.2f}%)")
print(f"F1-Score:  {f1:.4f} ({f1*100:.2f}%)")

print("\n" + "=" * 80)
print("ВИСНОВКИ:")
print("=" * 80)
print(f"\n1. Метод виявив {len(idx_anom)} аномалій ({len(idx_anom)/len(data)*100:.2f}% даних)")
print(f"2. З {len(gt_timestamps)} ground-truth подій виявлено: {len(gt_timestamps) - fn} ({(len(gt_timestamps) - fn)/len(gt_timestamps)*100:.0f}%)")
print(f"3. Precision = {prec*100:.1f}% означає, що {prec*100:.1f}% виявлених аномалій є справжніми")
print(f"4. Recall = {rec*100:.1f}% означає, що метод знайшов {rec*100:.1f}% відомих аномалій")
print(f"5. F1-Score = {f1*100:.1f}% — збалансована оцінка якості")
