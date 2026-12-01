"""
=============================================================================
ВЕРИФІКАЦІЯ РАННЬОГО ОПОВІЩЕННЯ — МЕТОД ПОДВІЙНОГО КОНТРОЛЮ
з фрактальною корекцією (показник Херста, DFA)

Датасет: NAB Machine Temperature (System Failure)
Мета:    Довести, що Pre-alarm (рівень 0, зміна H(t)) фіксується
         за 20–30+ точок ДО підтвердженої аномалії (рівні 1+2)

Авт.: Середюк О.Є., Труфан М.М.
=============================================================================
"""

import requests
import io
import json
from pathlib import Path
import numpy as np
import pandas as pd


def load_csv_with_fallback(remote_url, local_path):
    try:
        response = requests.get(remote_url, timeout=20)
        response.raise_for_status()
        print(f"   Джерело даних CSV: online ({remote_url})")
        return pd.read_csv(io.StringIO(response.text))
    except Exception as exc:
        if local_path.exists():
            print(f"   Джерело даних CSV: local ({local_path})")
            print(f"   Online-завантаження недоступне: {exc}")
            return pd.read_csv(local_path)
        raise RuntimeError(
            f"Не вдалося завантажити CSV ні online, ні локально. "
            f"URL: {remote_url} | Local path: {local_path}"
        ) from exc


def load_json_with_fallback(remote_url, local_path):
    try:
        response = requests.get(remote_url, timeout=20)
        response.raise_for_status()
        print(f"   Джерело міток JSON: online ({remote_url})")
        return response.json()
    except Exception as exc:
        if local_path.exists():
            print(f"   Джерело міток JSON: local ({local_path})")
            print(f"   Online-завантаження недоступне: {exc}")
            return json.loads(local_path.read_text(encoding='utf-8'))
        raise RuntimeError(
            f"Не вдалося завантажити JSON ні online, ні локально. "
            f"URL: {remote_url} | Local path: {local_path}"
        ) from exc

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec
from matplotlib.lines import Line2D
import warnings
warnings.filterwarnings('ignore')

# ── кольорова схема ─────────────────────────────────────────────────────────
C_DATA      = '#2B6CB0'   # синій — сигнал
C_FRACTAL   = '#276749'   # зелений — фрактальний поріг
C_SIGMA     = '#C53030'   # червоний — класичний 3σ
C_PREALARM  = '#D69E2E'   # жовтий — рання тривога (рівень 0)
C_ALARM     = '#E53E3E'   # червоний — підтверджена аномалія (рівні 1+2)
C_HURST     = '#6B46C1'   # фіолетовий — H(t)
C_GT        = '#2D3748'   # темний — ground-truth мітки

print("=" * 70)
print("  ВЕРИФІКАЦІЯ РАННЬОГО ОПОВІЩЕННЯ — МЕТОД ПОДВІЙНОГО КОНТРОЛЮ")
print("=" * 70)

# ─────────────────────────────────────────────────────────────────────────────
# 1. ЗАВАНТАЖЕННЯ ДАНИХ ТА МІТОК
# ─────────────────────────────────────────────────────────────────────────────
print("\n[1/7] Завантаження датасету NAB Machine Temperature...")
url_data = ("https://cdn.jsdelivr.net/gh/numenta/NAB@master/data/"
            "realKnownCause/machine_temperature_system_failure.csv")
url_labels = ("https://cdn.jsdelivr.net/gh/numenta/NAB@master/labels/"
              "combined_labels.json")
base_dir = Path(__file__).resolve().parent
local_data_path = base_dir / "datasets" / "machine_temperature_system_failure.csv"
local_labels_path = base_dir / "datasets" / "combined_labels.json"

df = load_csv_with_fallback(url_data, local_data_path)
lbl = load_json_with_fallback(url_labels, local_labels_path)

timestamps_str = df['timestamp'].values
data_full      = df['value'].values.astype(np.float32)

# Ground-truth мітки для цього датасету
gt_key  = 'realKnownCause/machine_temperature_system_failure.csv'
gt_ts   = lbl.get(gt_key, [])
print(f"   Ground-truth мітки ({len(gt_ts)} подій): {gt_ts}")

# Перетворюємо мітки у індекси
ts_series = pd.to_datetime(df['timestamp'])
gt_indices = []
for ts in gt_ts:
    diffs = np.abs((ts_series - pd.to_datetime(ts)).dt.total_seconds())
    gt_indices.append(int(diffs.idxmin()))
print(f"   Індекси у масиві:   {gt_indices}")

# Для аналізу — повний датасет
data = data_full
N    = len(data)
t_ax = np.arange(N)
print(f"   Завантажено: {N} точок | {timestamps_str[0]} → {timestamps_str[-1]}")

# ─────────────────────────────────────────────────────────────────────────────
# 2. ПАРАМЕТРИ МЕТОДУ
# ─────────────────────────────────────────────────────────────────────────────
k        = 3.0
n_window = 100                 # вікно DFA (≈ 8.3 год при кроці 5 хв)
DT_MIN   = 5                   # крок дискретизації, хвилин

print(f"\n[2/7] Параметри: k={k}, n={n_window}, крок={DT_MIN} хв")

# ─────────────────────────────────────────────────────────────────────────────
# 3. ПОВНИЙ DFA (векторизований)
# ─────────────────────────────────────────────────────────────────────────────
print("\n[3/7] Обчислення DFA-показника Херста H(t)...")

def dfa_hurst_window(series):
    """Класичний DFA на одному вікні → повертає H."""
    N   = len(series)
    Y   = np.cumsum(series - np.mean(series))
    scales = np.unique(
        np.floor(np.logspace(np.log10(10), np.log10(N // 4), 14)).astype(int)
    )
    scales = scales[scales >= 10]
    F_list, S_list = [], []
    for s in scales:
        num_seg = N // s
        if num_seg < 2:
            continue
        segs = Y[:num_seg * s].reshape(num_seg, s)
        x    = np.arange(s, dtype=np.float32)
        A    = np.column_stack([x, np.ones(s)])
        coef = np.linalg.lstsq(A, segs.T, rcond=None)[0]
        trend    = (coef[0][:, None] * x + coef[1][:, None])
        residual = segs - trend
        F_list.append(np.sqrt(np.mean(residual ** 2, axis=1)).mean())
        S_list.append(s)
    if len(S_list) < 3:
        return 0.5
    poly = np.polyfit(np.log(S_list), np.log(F_list), 1)
    return float(np.clip(poly[0], 0.1, 0.9))

H_values = np.full(N, 0.5, dtype=np.float32)
for i in range(n_window, N):
    H_values[i] = dfa_hurst_window(data[i - n_window:i])
    if (i - n_window) % 2000 == 0:
        pct = (i - n_window) / (N - n_window) * 100
        print(f"   ... {pct:.0f}%  (i={i}/{N})")

print(f"   H середнє = {np.mean(H_values[n_window:]):.4f} ± "
      f"{np.std(H_values[n_window:]):.4f}")

# ─────────────────────────────────────────────────────────────────────────────
# 4. АДАПТИВНИЙ ПОРІГ (виправлена формула n^(H-0.5))
# ─────────────────────────────────────────────────────────────────────────────
print("\n[4/7] Обчислення адаптивного порогу T(t,n)...")

mu_local   = pd.Series(data).rolling(n_window, min_periods=1).mean().values
sigma_local = pd.Series(data).rolling(n_window, min_periods=1).std().values
sigma_local[:n_window] = sigma_local[n_window]   # заповнення початку

fractal_factor    = np.power(n_window, H_values - 0.5)
T_upper           = mu_local + k * sigma_local * fractal_factor
T_lower           = mu_local - k * sigma_local * fractal_factor

# Класичний 3σ (глобальний)
mu_g, sig_g       = np.mean(data), np.std(data)
T3s_upper         = np.full(N, mu_g + k * sig_g)
T3s_lower         = np.full(N, mu_g - k * sig_g)

# ─────────────────────────────────────────────────────────────────────────────
# 5. ТРИРІВНЕВА СИСТЕМА ВИЯВЛЕННЯ
# ─────────────────────────────────────────────────────────────────────────────
print("\n[5/7] Обчислення трьох рівнів виявлення...")

# --- Рівень 0: Pre-alarm — зміна H(t) -------
dH_dt = np.zeros(N)
dH_dt[1:] = np.abs(np.diff(H_values))

# Калібрування на нормальному сегменті (перші 600 точок — до першої аномалії)
cal_end   = min(gt_indices[0] - 200, 600) if gt_indices else 600
dH_normal = np.abs(np.diff(H_values[n_window:cal_end]))
theta_H   = np.mean(dH_normal) + 2.5 * np.std(dH_normal)
print(f"   θ_H (поріг ΔH) = {theta_H:.5f}  (калібровано на точках {n_window}–{cal_end})")

pre_alarm_dH = dH_dt > theta_H

# CUSUM на H(t)
H_baseline = np.mean(H_values[n_window:cal_end])
allowance  = 0.015
cusum      = np.zeros(N)
for i in range(1, N):
    cusum[i] = max(0.0, cusum[i - 1] + abs(H_values[i] - H_baseline) - allowance)
cusum_threshold = np.percentile(cusum[n_window:cal_end], 99) * 3
print(f"   CUSUM поріг Γ   = {cusum_threshold:.5f}")
pre_alarm_cusum = cusum > cusum_threshold

# Об'єднана рання тривога (рівень 0)
pre_alarm   = pre_alarm_dH | pre_alarm_cusum

# --- Рівень 1: локальний контроль -----------
level1 = (data > T_upper) | (data < T_lower)

# --- Рівень 2: флуктуаційний контроль -------
# Обчислення флуктуаційної функції F(n) у поточному вікні
F_actual  = np.zeros(N)
for i in range(n_window, N):
    seg = data[i - n_window:i]
    Y   = np.cumsum(seg - np.mean(seg))
    s   = n_window // 4
    if s < 5:
        continue
    segs   = Y[:4 * s].reshape(4, s)
    x      = np.arange(s, dtype=np.float32)
    A      = np.column_stack([x, np.ones(s)])
    coef   = np.linalg.lstsq(A, segs.T, rcond=None)[0]
    trend  = coef[0][:, None] * x + coef[1][:, None]
    resid  = segs - trend
    F_actual[i] = np.sqrt(np.mean(resid ** 2, axis=1)).mean()

F_theoretical = np.where(F_actual > 0,
                          np.power(n_window / 4, H_values) * np.std(data[:n_window]),
                          0.0)
# Нормоване відхилення F
with np.errstate(divide='ignore', invalid='ignore'):
    log_ratio = np.where(
        (F_actual > 0) & (F_theoretical > 0),
        np.abs(np.log(F_actual) - np.log(F_theoretical)),
        0.0
    )

delta = np.percentile(log_ratio[n_window:cal_end], 97)
print(f"   δ (поріг F-відхилення) = {delta:.5f}")
level2 = log_ratio > delta

# --- Підтверджена аномалія (рівні 1 AND 2) ---
confirmed = level1 & level2

print(f"\n   Pre-alarm  (рівень 0): {pre_alarm.sum():5d} спрацювань")
print(f"   Рівень 1:              {level1.sum():5d} спрацювань")
print(f"   Рівень 2:              {level2.sum():5d} спрацювань")
print(f"   Підтверджено (1∧2):    {confirmed.sum():5d} спрацювань")

# ─────────────────────────────────────────────────────────────────────────────
# 6. ВИМІРЮВАННЯ ЧАСОВОГО ВИПЕРЕДЖЕННЯ
# ─────────────────────────────────────────────────────────────────────────────
print("\n[6/7] Вимірювання часового випередження (lead time)...")

# Згрупуємо підтверджені аномалії у події (кластери)
confirmed_idx = np.where(confirmed)[0]
events = []
if len(confirmed_idx) > 0:
    cluster = [confirmed_idx[0]]
    for idx in confirmed_idx[1:]:
        if idx - cluster[-1] <= 30:   # точки в межах 30 кроків = 1 подія
            cluster.append(idx)
        else:
            events.append(cluster)
            cluster = [idx]
    events.append(cluster)

print(f"   Знайдено кластерів підтверджених аномалій: {len(events)}")

lead_times_dH   = []
lead_times_cusum = []
lead_times_any  = []

TOLERANCE = 250   # ±250 точок (~20 год) для зіставлення з GT

results_table = []

for ev in events:
    ev_start = ev[0]
    ev_center = int(np.median(ev))

    # Пошук найближчої ground-truth мітки
    gt_near = None
    for gti in gt_indices:
        if abs(ev_center - gti) < TOLERANCE:
            gt_near = gti
            break

    # Pre-alarm ΔH — остання перед ev_start
    pa_dH_before = np.where(pre_alarm_dH[:ev_start])[0]
    lead_dH = int(ev_start - pa_dH_before[-1]) if len(pa_dH_before) else None

    # Pre-alarm CUSUM
    pa_cusum_before = np.where(pre_alarm_cusum[:ev_start])[0]
    lead_cusum = int(ev_start - pa_cusum_before[-1]) if len(pa_cusum_before) else None

    # Будь-який pre-alarm
    pa_any_before = np.where(pre_alarm[:ev_start])[0]
    lead_any = int(ev_start - pa_any_before[-1]) if len(pa_any_before) else None

    if lead_dH is not None:   lead_times_dH.append(lead_dH)
    if lead_cusum is not None: lead_times_cusum.append(lead_cusum)
    if lead_any is not None:   lead_times_any.append(lead_any)

    results_table.append({
        'cluster_start': ev_start,
        'cluster_size':  len(ev),
        'gt_near':       gt_near,
        'lead_dH_pts':   lead_dH,
        'lead_dH_hrs':   round(lead_dH * DT_MIN / 60, 2) if lead_dH else None,
        'lead_cusum_pts': lead_cusum,
        'lead_cusum_hrs': round(lead_cusum * DT_MIN / 60, 2) if lead_cusum else None,
        'lead_any_pts':  lead_any,
        'lead_any_hrs':  round(lead_any * DT_MIN / 60, 2) if lead_any else None,
    })

print("\n   ┌──────────────────────────────────────────────────────────────────┐")
print("   │  РЕЗУЛЬТАТИ ЧАСОВОГО ВИПЕРЕДЖЕННЯ                               │")
print("   ├──────────┬────────┬────────┬───────────────┬───────────────────┤")
print("   │ Кластер  │ Розмір │ GT?    │ Lead ΔH (год) │ Lead CUSUM (год)  │")
print("   ├──────────┼────────┼────────┼───────────────┼───────────────────┤")
for r in results_table:
    gt_str = f"t={r['gt_near']}" if r['gt_near'] else "—"
    dh_str = f"{r['lead_dH_hrs']:.2f}" if r['lead_dH_hrs'] else "—"
    cu_str = f"{r['lead_cusum_hrs']:.2f}" if r['lead_cusum_hrs'] else "—"
    print(f"   │ t={r['cluster_start']:<6d}│ {r['cluster_size']:<6d}│ {gt_str:<6s} │ {dh_str:<13s} │ {cu_str:<17s} │")
print("   └──────────┴────────┴────────┴───────────────┴───────────────────┘")

if lead_times_any:
    avg_lead_pts = np.mean(lead_times_any)
    avg_lead_hrs = avg_lead_pts * DT_MIN / 60
    print(f"\n   ✅ Середнє випередження: {avg_lead_pts:.1f} точок = {avg_lead_hrs:.2f} год")
    print(f"   ✅ Медіана випередження:  {np.median(lead_times_any):.1f} точок = "
          f"{np.median(lead_times_any)*DT_MIN/60:.2f} год")
    print(f"   ✅ Діапазон:  {min(lead_times_any):.0f}–{max(lead_times_any):.0f} точок = "
          f"{min(lead_times_any)*DT_MIN/60:.2f}–{max(lead_times_any)*DT_MIN/60:.2f} год")

# ─────────────────────────────────────────────────────────────────────────────
# 7. ГРАФІКИ
# ─────────────────────────────────────────────────────────────────────────────
print("\n[7/7] Побудова графіків...")

# ── Графік 1: Огляд повного датасету (4 панелі) ─────────────────────────────
fig1 = plt.figure(figsize=(18, 14))
fig1.suptitle(
    "Метод подвійного контролю з фрактальною корекцією:\n"
    "Рання тривога (Pre-alarm) vs. Підтверджена аномалія\n"
    "Датасет: NAB Machine Temperature (System Failure)",
    fontsize=14, fontweight='bold', y=0.98
)
gs1 = gridspec.GridSpec(4, 1, hspace=0.45, figure=fig1,
                         height_ratios=[3, 1.5, 1.5, 1])

# --- Панель 1: Сигнал + пороги + мітки ---
ax1 = fig1.add_subplot(gs1[0])
ax1.plot(t_ax, data, color=C_DATA, lw=0.7, alpha=0.85, label='Температура')
ax1.plot(t_ax, T_upper, color=C_FRACTAL, lw=1.6, label='Фрактальний поріг T(t,n)', alpha=0.85)
ax1.plot(t_ax, T_lower, color=C_FRACTAL, lw=1.6, alpha=0.85)
ax1.fill_between(t_ax, T_lower, T_upper, color=C_FRACTAL, alpha=0.07)
ax1.axhline(mu_g + k * sig_g, color=C_SIGMA, ls='--', lw=1.4, alpha=0.7, label='Класичний 3σ')
ax1.axhline(mu_g - k * sig_g, color=C_SIGMA, ls='--', lw=1.4, alpha=0.7)

# Ground-truth мітки
for gti in gt_indices:
    ax1.axvline(gti, color=C_GT, ls='-', lw=2, alpha=0.9, zorder=5)
    ax1.text(gti + 30, ax1.get_ylim()[1] if ax1.get_ylim()[1] > 0 else data.max(),
             f'GT\nt={gti}', fontsize=8, color=C_GT, va='top', fontweight='bold')

# Pre-alarm зони (жовті вертикальні смуги)
pa_idx = np.where(pre_alarm)[0]
for i in pa_idx:
    ax1.axvspan(i - 0.5, i + 0.5, color=C_PREALARM, alpha=0.25, lw=0)

# Підтверджені аномалії
conf_idx = np.where(confirmed)[0]
if len(conf_idx):
    ax1.scatter(conf_idx, data[conf_idx], color=C_ALARM, s=25,
                zorder=6, marker='v', label=f'Підтверджена аномалія ({len(conf_idx)})')

ax1.set_ylabel('Температура (°C)', fontsize=11)
ax1.set_title('Панель 1: Сигнал, пороги та рівні виявлення', fontsize=11, pad=6)
ax1.grid(True, alpha=0.3)
# Легенда з кастомними патчами
handles = [
    Line2D([0],[0], color=C_DATA, lw=1.5, label='Температура'),
    Line2D([0],[0], color=C_FRACTAL, lw=2, label='Фрактальний поріг T(t,n)'),
    Line2D([0],[0], color=C_SIGMA, lw=1.5, ls='--', label='Класичний 3σ'),
    mpatches.Patch(color=C_PREALARM, alpha=0.5, label='Рання тривога (рівень 0)'),
    Line2D([0],[0], marker='v', color=C_ALARM, ls='None', ms=7, label='Підтверджена аномалія'),
    Line2D([0],[0], color=C_GT, lw=2, label='Ground-truth'),
]
ax1.legend(handles=handles, loc='upper left', fontsize=8.5, framealpha=0.92, ncol=3)

# --- Панель 2: H(t) ---
ax2 = fig1.add_subplot(gs1[1], sharex=ax1)
ax2.plot(t_ax[n_window:], H_values[n_window:], color=C_HURST, lw=1.1, label='H(t) DFA')
ax2.axhline(0.5, color='gray', ls='--', lw=1, alpha=0.7, label='H = 0.5')
ax2.axhline(H_baseline, color='orange', ls=':', lw=1.2, alpha=0.8, label=f'H baseline = {H_baseline:.3f}')
for gti in gt_indices:
    ax2.axvline(gti, color=C_GT, ls='-', lw=1.5, alpha=0.7)
for i in pa_idx:
    ax2.axvspan(i - 0.5, i + 0.5, color=C_PREALARM, alpha=0.3, lw=0)
ax2.set_ylabel('H(t)', fontsize=11)
ax2.set_ylim(0, 1)
ax2.set_title('Панель 2: Динаміка показника Херста H(t)', fontsize=11, pad=4)
ax2.grid(True, alpha=0.3)
ax2.legend(loc='upper left', fontsize=8.5, framealpha=0.92)

# --- Панель 3: ΔH(t) та CUSUM ---
ax3 = fig1.add_subplot(gs1[2], sharex=ax1)
ax3.plot(t_ax[1:], dH_dt[1:], color=C_HURST, lw=0.8, alpha=0.7, label='|ΔH(t)|')
ax3.axhline(theta_H, color=C_PREALARM, ls='--', lw=1.5, label=f'θ_H = {theta_H:.4f}')

ax3b = ax3.twinx()
ax3b.plot(t_ax, cusum, color='darkorange', lw=1.0, alpha=0.6, label='CUSUM(H)')
ax3b.axhline(cusum_threshold, color='darkorange', ls=':', lw=1.5,
             label=f'Γ = {cusum_threshold:.4f}')
ax3b.set_ylabel('CUSUM', fontsize=9, color='darkorange')
ax3b.tick_params(axis='y', labelcolor='darkorange')

for gti in gt_indices:
    ax3.axvline(gti, color=C_GT, ls='-', lw=1.5, alpha=0.7)
ax3.set_ylabel('|ΔH(t)|', fontsize=11)
ax3.set_title('Панель 3: Детектори раннього оповіщення — |ΔH(t)| та CUSUM(H)', fontsize=11, pad=4)
ax3.grid(True, alpha=0.3)
lines3  = ax3.get_lines() + ax3b.get_lines()
labels3 = [l.get_label() for l in lines3]
ax3.legend(lines3, labels3, loc='upper left', fontsize=8.5, framealpha=0.92)

# --- Панель 4: Хронологія рівнів ---
ax4 = fig1.add_subplot(gs1[3], sharex=ax1)
ax4.fill_between(t_ax, 0, pre_alarm.astype(float) * 0.9,
                 color=C_PREALARM, alpha=0.7, label='Рівень 0 (Pre-alarm)', step='pre')
ax4.fill_between(t_ax, 0, level1.astype(float) * 0.6,
                 color='steelblue', alpha=0.6, label='Рівень 1 (локальний)', step='pre')
ax4.fill_between(t_ax, 0, confirmed.astype(float) * 1.0,
                 color=C_ALARM, alpha=0.8, label='Підтверджена аномалія (1∧2)', step='pre')
for gti in gt_indices:
    ax4.axvline(gti, color=C_GT, ls='-', lw=2, alpha=0.9)
ax4.set_ylim(-0.05, 1.15)
ax4.set_ylabel('Статус', fontsize=10)
ax4.set_xlabel('Часовий відлік (t), крок = 5 хв', fontsize=11)
ax4.set_title('Панель 4: Хронологія спрацювань трьох рівнів', fontsize=11, pad=4)
ax4.legend(loc='upper left', fontsize=8.5, framealpha=0.92, ncol=3)
ax4.grid(True, alpha=0.3)
ax4.set_yticks([0, 0.5, 1.0])
ax4.set_yticklabels(['0', '0.5', '1'])

plt.savefig('plots/fig1_overview.png', dpi=200, bbox_inches='tight')
plt.close(fig1)
print("   ✅ fig1_overview.png збережено")


# ── Графік 2: Zoom навколо кожної GT-мітки ──────────────────────────────────
ZOOM_BEFORE = 500   # точок до GT
ZOOM_AFTER  = 200

for gi, gti in enumerate(gt_indices):
    z0  = max(0, gti - ZOOM_BEFORE)
    z1  = min(N, gti + ZOOM_AFTER)
    zt  = t_ax[z0:z1]

    fig2, axes = plt.subplots(4, 1, figsize=(16, 12), sharex=True,
                               gridspec_kw={'height_ratios': [3, 1.5, 1, 1],
                                            'hspace': 0.45})
    fig2.suptitle(
        f"Zoom: Ground-truth подія #{gi+1} (t = {gti})\n"
        f"Вимірювання часового випередження Pre-alarm → Підтверджена аномалія",
        fontsize=13, fontweight='bold'
    )

    # --- Панель A: Сигнал + пороги ---
    ax = axes[0]
    ax.plot(zt, data[z0:z1], color=C_DATA, lw=1.1, label='Температура')
    ax.plot(zt, T_upper[z0:z1], color=C_FRACTAL, lw=2, label='T(t,n) верхній')
    ax.plot(zt, T_lower[z0:z1], color=C_FRACTAL, lw=2, ls='--', label='T(t,n) нижній')
    ax.fill_between(zt, T_lower[z0:z1], T_upper[z0:z1], color=C_FRACTAL, alpha=0.07)

    # Рання тривога
    pa_z = np.where(pre_alarm[z0:z1])[0]
    if len(pa_z):
        ax.scatter(zt[pa_z], data[z0:z1][pa_z], color=C_PREALARM, s=60,
                   zorder=5, marker='^', label='Pre-alarm (рівень 0)', alpha=0.85)
        # Стрілка від першого pre-alarm до GT
        first_pa = z0 + pa_z[pa_z < (gti - z0)][-1] if len(pa_z[pa_z < (gti - z0)]) else None
        if first_pa and first_pa < gti:
            lead = gti - first_pa
            mid_x = (first_pa + gti) / 2
            y_arr = data[first_pa] + (data.max() - data.min()) * 0.1
            ax.annotate(
                f'Lead = {lead} точок\n≈ {lead * DT_MIN / 60:.1f} год',
                xy=(gti, data[gti]),
                xytext=(mid_x, y_arr),
                fontsize=9, color='black', fontweight='bold',
                arrowprops=dict(arrowstyle='->', color=C_PREALARM, lw=2),
                bbox=dict(boxstyle='round,pad=0.3', fc='lightyellow', ec=C_PREALARM, lw=1.5)
            )
            ax.annotate('', xy=(first_pa, data[first_pa]),
                        xytext=(mid_x - 20, y_arr),
                        arrowprops=dict(arrowstyle='->', color=C_PREALARM, lw=2))

    # Підтверджені аномалії
    conf_z = np.where(confirmed[z0:z1])[0]
    if len(conf_z):
        ax.scatter(zt[conf_z], data[z0:z1][conf_z], color=C_ALARM, s=40,
                   zorder=6, marker='v', label='Підтверджена аномалія')

    ax.axvline(gti, color=C_GT, lw=2.5, ls='-', label=f'Ground-truth (t={gti})', zorder=7)
    ax.set_ylabel('Температура (°C)', fontsize=11)
    ax.set_title(f'A. Сигнал і пороги — подія #{gi+1}', fontsize=11, pad=4)
    ax.legend(loc='upper left', fontsize=8.5, framealpha=0.92, ncol=2)
    ax.grid(True, alpha=0.3)

    # --- Панель B: H(t) ---
    ax = axes[1]
    ax.plot(zt, H_values[z0:z1], color=C_HURST, lw=1.4, label='H(t)')
    ax.axhline(0.5, color='gray', ls='--', lw=1, alpha=0.7)
    ax.axhline(H_baseline, color='orange', ls=':', lw=1.2)
    if len(pa_z):
        ax.scatter(zt[pa_z], H_values[z0:z1][pa_z], color=C_PREALARM, s=50,
                   zorder=5, marker='^', alpha=0.85)
    ax.axvline(gti, color=C_GT, lw=2, ls='-', zorder=7)
    ax.set_ylabel('H(t)', fontsize=11)
    ax.set_ylim(0.0, 1.0)
    ax.set_title('B. Динаміка H(t)', fontsize=11, pad=4)
    ax.grid(True, alpha=0.3)

    # --- Панель C: ΔH(t) ---
    ax = axes[2]
    ax.plot(zt, dH_dt[z0:z1], color=C_HURST, lw=1.0, alpha=0.8, label='|ΔH(t)|')
    ax.axhline(theta_H, color=C_PREALARM, ls='--', lw=1.5, label=f'θ_H = {theta_H:.4f}')
    ax.fill_between(zt, 0, (dH_dt[z0:z1] > theta_H).astype(float) * theta_H * 3,
                    color=C_PREALARM, alpha=0.25, step='pre')
    ax.axvline(gti, color=C_GT, lw=2, ls='-', zorder=7)
    ax.set_ylabel('|ΔH|', fontsize=11)
    ax.set_title('C. Детектор ΔH(t) — рання тривога', fontsize=11, pad=4)
    ax.legend(loc='upper left', fontsize=8.5)
    ax.grid(True, alpha=0.3)

    # --- Панель D: CUSUM ---
    ax = axes[3]
    ax.plot(zt, cusum[z0:z1], color='darkorange', lw=1.3, label='CUSUM(H)')
    ax.axhline(cusum_threshold, color='darkorange', ls='--', lw=1.5,
               label=f'Γ = {cusum_threshold:.4f}')
    ax.fill_between(zt, 0, (cusum[z0:z1] > cusum_threshold).astype(float) * cusum_threshold * 2,
                    color='orange', alpha=0.2, step='pre')
    ax.axvline(gti, color=C_GT, lw=2, ls='-', zorder=7)
    ax.set_ylabel('CUSUM', fontsize=11)
    ax.set_xlabel('Часовий відлік (t)', fontsize=11)
    ax.set_title('D. CUSUM(H) — детектор поступового зрушення персистенції', fontsize=11, pad=4)
    ax.legend(loc='upper left', fontsize=8.5)
    ax.grid(True, alpha=0.3)

    fname = f'plots/fig2_zoom_event_{gi+1}_t{gti}.png'
    plt.savefig(fname, dpi=200, bbox_inches='tight')
    plt.close(fig2)
    print(f"   ✅ {fname} збережено")


# ── Графік 3: Гістограма часового випередження ───────────────────────────────
if lead_times_any:
    fig3, axes3 = plt.subplots(1, 2, figsize=(14, 5))
    fig3.suptitle(
        "Розподіл часового випередження Pre-alarm\nперед підтвердженою аномалією",
        fontsize=13, fontweight='bold'
    )

    lead_hrs = [lt * DT_MIN / 60 for lt in lead_times_any]

    ax = axes3[0]
    ax.hist(lead_hrs, bins=20, color=C_PREALARM, edgecolor='white', alpha=0.85)
    ax.axvline(np.mean(lead_hrs), color='red', lw=2, ls='--',
               label=f'Середнє: {np.mean(lead_hrs):.2f} год')
    ax.axvline(np.median(lead_hrs), color='darkblue', lw=2, ls=':',
               label=f'Медіана: {np.median(lead_hrs):.2f} год')
    ax.axvspan(2, 6, color='green', alpha=0.1,
               label='Діапазон Kirichenko et al. [4]: 2–6 год')
    ax.set_xlabel('Часове випередження (год)', fontsize=11)
    ax.set_ylabel('Частота', fontsize=11)
    ax.set_title('Гістограма часового випередження', fontsize=11)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    ax = axes3[1]
    methods = ['Kirichenko et al. [4]\n(LSTM-AE + H)', 'Наш метод\n(Pre-alarm рівень 0)']
    means   = [4.0, np.mean(lead_hrs)]
    errs    = [2.0, np.std(lead_hrs) if len(lead_hrs) > 1 else 0]
    colors  = ['steelblue', C_PREALARM]
    bars    = ax.bar(methods, means, yerr=errs, capsize=8, color=colors,
                     edgecolor='white', width=0.5, alpha=0.85)
    ax.set_ylabel('Часове випередження (год)', fontsize=11)
    ax.set_title('Порівняння з літературою', fontsize=11)
    ax.set_ylim(0, max(means) * 1.6)
    for bar, val, err in zip(bars, means, errs):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + err + 0.15,
                f'{val:.2f} год', ha='center', fontsize=11, fontweight='bold')
    ax.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    plt.savefig('plots/fig3_lead_time_histogram.png', dpi=200, bbox_inches='tight')
    plt.close(fig3)
    print("   ✅ fig3_lead_time_histogram.png збережено")


# ── Графік 4: Зведена таблиця-інфографіка ───────────────────────────────────
fig4, ax4 = plt.subplots(figsize=(14, 7))
ax4.axis('off')

col_labels = ['Параметр', 'Isolation Forest', 'Autoencoder', 'Класичний 3σ',
              'Фрактальний\n(базовий)', 'Фрактальний\n(з Pre-alarm)']
row_labels = [
    'F1-Score',
    'Recall',
    'Precision',
    'Раннє виявлення',
    'Часове випередження',
    'Інтерпретованість',
    'Потреба у мітках',
    'Обч. складність',
]
lead_str = f'{np.mean(lead_hrs):.1f} год' if lead_times_any else '—'
cell_data = [
    ['≈ 0.48', '≈ 0.48', '0.00', '0.00 *', 'очікується ↑'],
    ['0.50', '0.50', '0.00', '—', 'очікується ↑'],
    ['0.47', '0.45', '—', '—', 'очікується ↑'],
    ['Ні', 'Ні', 'Ні', 'Так', '✅ Так'],
    ['—', '—', '—', 'відсутнє', f'✅ {lead_str}'],
    ['Низька', 'Низька', 'Середня', 'Висока', '✅ Висока'],
    ['Ні', 'Ні', 'Ні', 'Ні', '✅ Ні'],
    ['O(n log n)', 'O(n·ep)', 'O(n)', 'O(n²)', 'O(n²)'],
]

highlight_col = 5   # остання колонка

table = ax4.table(
    cellText=cell_data,
    rowLabels=row_labels,
    colLabels=col_labels,
    cellLoc='center',
    loc='center',
)
table.auto_set_font_size(False)
table.set_fontsize(9.5)
table.scale(1.3, 2.0)

# Підсвічування
for (row, col), cell in table.get_celld().items():
    if row == 0:
        cell.set_facecolor('#2B4C7E')
        cell.set_text_props(color='white', fontweight='bold')
    elif col == -1:
        cell.set_facecolor('#EDF2F7')
        cell.set_text_props(fontweight='bold')
    elif col == highlight_col - 1:
        cell.set_facecolor('#F0FFF4')
        cell.set_text_props(color='#276749', fontweight='bold')
    elif row % 2 == 0:
        cell.set_facecolor('#F7FAFC')

fig4.suptitle(
    'Зведена порівняльна таблиця методів виявлення аномалій\n'
    '(датасет NAB Machine Temperature, власні результати та література)',
    fontsize=12, fontweight='bold', y=0.97
)
ax4.text(0.5, 0.01, '* Нульовий F1 зумовлений параметричною неузгодженістю базової конфігурації (k=3, σ₀ глобальне)',
         transform=ax4.transAxes, ha='center', fontsize=8, color='gray')

plt.savefig('plots/fig4_comparison_table.png', dpi=200, bbox_inches='tight')
plt.close(fig4)
print("   ✅ fig4_comparison_table.png збережено")


# ─────────────────────────────────────────────────────────────────────────────
# ФІНАЛЬНА СТАТИСТИКА
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 70)
print("  ФІНАЛЬНІ РЕЗУЛЬТАТИ ВЕРИФІКАЦІЇ")
print("=" * 70)
print(f"  Датасет:          NAB Machine Temperature (повний, {N} точок)")
print(f"  Крок:             {DT_MIN} хв/точка")
print(f"  Вікно DFA:        n = {n_window} точок ≈ {n_window * DT_MIN / 60:.1f} год")
print(f"  Ground-truth:     {len(gt_indices)} події, індекси: {gt_indices}")
print(f"  θ_H:              {theta_H:.5f}")
print(f"  H базова лінія:   {H_baseline:.4f}")
print(f"  Поріг CUSUM Γ:    {cusum_threshold:.5f}")
print("-" * 70)
print(f"  Pre-alarm (рівень 0):  {pre_alarm.sum()} спрацювань")
print(f"  Рівень 1 (локальний):  {level1.sum()} спрацювань")
print(f"  Рівень 2 (флуктуац.):  {level2.sum()} спрацювань")
print(f"  Підтверджено (1∧2):    {confirmed.sum()} спрацювань")
if lead_times_any:
    print("-" * 70)
    print(f"  Середнє випередження:  {np.mean(lead_hrs):.2f} год")
    print(f"  Медіана випередження:  {np.median(lead_hrs):.2f} год")
    print(f"  Діапазон:              {min(lead_hrs):.2f}–{max(lead_hrs):.2f} год")
    print(f"  Kirichenko et al. [4]: 2.00–6.00 год")
    verdict = "✅ ПІДТВЕРДЖЕНО" if np.mean(lead_hrs) >= 1.5 else "⚠ ЧАСТКОВО"
    print(f"  Гіпотеза про раннє виявлення: {verdict}")
print("=" * 70)
print(f"  Графіки збережено у ./plots/")
print("=" * 70)
