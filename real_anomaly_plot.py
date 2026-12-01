import os
import numpy as np
import pandas as pd
import requests
import io
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from numpy.lib.stride_tricks import sliding_window_view

# =============================================
# Налаштування для збереження графіків (non-interactive режим)
import matplotlib
matplotlib.use("Agg")

PLOTS_DIR = "plots"
os.makedirs(PLOTS_DIR, exist_ok=True)

print("=" * 80)
print("ФІНАЛЬНИЙ ЕКСПЕРИМЕНТАЛЬНИЙ СКРИПТ")
print("Метод подвійного контролю з фрактальною корекцією")
print("Формула: T(t,n) = μ_t ± k · σ₀ · n^(H-0.5)")
print("=" * 80)

# =============================================
# 1. Завантаження ПОВНОГО реального датасету NAB
print("\n1. Завантаження датасету NAB Machine Temperature...")
url = "https://raw.githubusercontent.com/numenta/NAB/master/data/realKnownCause/machine_temperature_system_failure.csv"
df = pd.read_csv(io.StringIO(requests.get(url).text))

timestamps_str = df["timestamp"].values
data = df["value"].values.astype(np.float64)      # повний ряд (~22 700 точок)
t = np.arange(len(data))

print(f"✅ Датасет завантажено: {len(data)} точок")
print(f"   Період: {timestamps_str[0]} — {timestamps_str[-1]}")
print(f"   Діапазон: [{data.min():.2f}, {data.max():.2f}] °C")

# =============================================
# 2. Параметри методу (як у ваших тезах)
k = 3.0                    # коефіцієнт значущості (3σ)
n_window = 100             # розмір ковзного вікна

# Локальне середнє μ_t
mu_t = pd.Series(data).rolling(window=n_window, min_periods=1).mean().values

# =============================================
# 3. БАЗОВЕ σ₀ — обчислюється тільки на першому (нормальному) вікні
# Це ключове виправлення: σ₀ стабільне і не залежить від аномалій
sigma_0 = np.std(data[:n_window])
print(f"   Базове σ₀ (на першому вікні) = {sigma_0:.4f}")

# =============================================
# 4. Повний Detrended Fluctuation Analysis (DFA)
def dfa_hurst_full(series, window=n_window, step=5):
    """
    Повний класичний DFA для оцінки показника Херста H(t).
    Обчислюється кожні 'step' точок для прискорення,
    потім значення лінійно інтерполюються на весь ряд.
    """
    N = len(series)
    indices = list(range(window, N, step))
    if indices[-1] != N - 1:
        indices.append(N - 1)

    H_sparse = np.full(len(indices), 0.5, dtype=np.float64)

    for pos, i in enumerate(indices):
        sub = series[i - window:i]
        Y = np.cumsum(sub - np.mean(sub))          # Крок 1: інтегрування

        # Масштаби n (логарифмічно)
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
            # Векторне детрендування
            coeffs = np.linalg.lstsq(A, segments.T, rcond=None)[0]
            trends = coeffs[0][:, None] * x + coeffs[1][:, None]
            detrended = segments - trends
            F_vals.append(np.sqrt(np.mean(detrended**2, axis=1)).mean())
            valid_scales.append(n)

        # Крок 5: логарифмічна регресія → H
        F_vals = np.array(F_vals)
        valid = F_vals > 0
        if np.sum(valid) > 2:
            poly = np.polyfit(np.log(np.array(valid_scales)[valid]), np.log(F_vals[valid]), 1)
            H_sparse[pos] = np.clip(poly[0], 0.1, 0.9)

    # Інтерполяція на весь ряд
    H = np.full(N, 0.5, dtype=np.float64)
    H = np.interp(np.arange(N), indices, H_sparse)
    return np.clip(H, 0.1, 0.9)


print(f"\n⏳ Обчислення повного DFA (вікно={n_window}, крок=5)...")
H = dfa_hurst_full(data)
print(f"✅ DFA завершено! Середнє H = {H[n_window:].mean():.4f}")

# =============================================
# 5. ФРАКТАЛЬНИЙ ПОРІГ — ПРАВИЛЬНА ФОРМУЛА
# T(t,n) = μ_t ± k · σ₀ · n^(H-0.5)
exponent = H - 0.5
T_tn_upper = mu_t + k * sigma_0 * (n_window ** exponent)
T_tn_lower = mu_t - k * sigma_0 * (n_window ** exponent)

print(f"✅ Фрактальний поріг обчислено за формулою: T(t,n) = μ_t ± {k}·σ₀·n^(H-0.5)")

# =============================================
# 6. Класичний 3σ (для порівняння)
global_mean = np.mean(data)
global_std = np.std(data)
t3_upper = np.full(len(data), global_mean + k * global_std)
t3_lower = np.full(len(data), global_mean - k * global_std)

# =============================================
# 7. Ground-truth аномалії NAB + метрики
gt_timestamps = [
    "2013-12-11 06:00:00",
    "2013-12-16 17:25:00",
    "2014-01-28 13:55:00",
    "2014-02-08 14:30:00"
]

gt_indices = []
ts_dt = pd.to_datetime(timestamps_str)
for ts_str in gt_timestamps:
    target = pd.to_datetime(ts_str)
    idx = np.argmin(np.abs(ts_dt - target))
    gt_indices.append(idx)
gt_indices = np.array(gt_indices)
tolerance = 120   # ±10 годин

def compute_metrics(detected_idx, gt_idx, tol, total):
    tp = fp = 0
    for d in detected_idx:
        if any(abs(d - g) <= tol for g in gt_idx):
            tp += 1
        else:
            fp += 1
    fn = sum(1 for g in gt_idx if not any(abs(d - g) <= tol for d in detected_idx))
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0
    return {"TP": tp, "FP": fp, "FN": fn, "Precision": prec, "Recall": rec, "F1": f1}

# =============================================
# 8. ФІНАЛЬНИЙ ГРАФІК (один великий + inset H(t))
fig = plt.figure(figsize=(18, 9))
gs = GridSpec(1, 1)
ax = fig.add_subplot(gs[0])

# Основний графік
ax.plot(t, data, color='steelblue', lw=0.8, alpha=0.75, label='Реальні дані температури')

# Фрактальні пороги
ax.plot(t, T_tn_upper, 'g-', lw=2.2, label='Верхній фрактальний поріг T(t,n)')
ax.plot(t, T_tn_lower, 'g--', lw=1.8, label='Нижній фрактальний поріг T(t,n)')
ax.fill_between(t, T_tn_lower, T_tn_upper, color='green', alpha=0.07, label='Фрактальна зона допуску')

# Класичний 3σ
ax.axhline(y=global_mean + k*global_std, color='red', ls=':', lw=2, alpha=0.7, label='Статичний поріг 3σ')

# Аномалії
anomaly_mask = (data > T_tn_upper) | (data < T_tn_lower)
idx_anom = np.where(anomaly_mask)[0]
ax.scatter(idx_anom, data[idx_anom], facecolors='none', edgecolors='darkorange', s=110, lw=2,
           label=f'Виявлені аномалії ({len(idx_anom)})', zorder=6)

ax.set_xlabel('Часовий відлік k (t)', fontsize=14)
ax.set_ylabel('Температура (°C)', fontsize=14)
ax.set_title(
    r'Метод подвійного контролю з фрактальною корекцією — $T(t,n)=\mu_t \pm k \cdot \sigma_0 \cdot n^{H(t)-0.5}$',
    fontsize=15, pad=15
)
ax.legend(loc='upper left', fontsize=11)
ax.grid(True, alpha=0.25)

# Вбудований графік H(t)
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
ax_inset = inset_axes(ax, width="38%", height="32%", loc='lower right', borderpad=1)
ax_inset.plot(t[n_window:], H[n_window:], color='purple', lw=1.6, label='H(t) — DFA')
ax_inset.axhline(0.5, color='red', ls='--', lw=1.2, label='H = 0.5')
ax_inset.set_xlabel('k (t)', fontsize=9)
ax_inset.set_ylabel('H', fontsize=9)
ax_inset.set_title('Показник Херста H(t)', fontsize=10, fontweight='bold')
ax_inset.legend(fontsize=8)
ax_inset.grid(True, alpha=0.3)

plt.tight_layout()
save_path = os.path.join(PLOTS_DIR, "FINAL_fractal_DFA_plot.png")
fig.savefig(save_path, dpi=300, bbox_inches='tight')
print(f"\n✅ ФІНАЛЬНИЙ ГРАФІК збережено: {save_path}")
plt.close(fig)

print("\n" + "="*80)
print("ГОТОВО! Код повністю відповідає формулі з ваших тез.")
print("Використовується σ₀ (базове) і корекція n^(H-0.5)")
print("="*80)