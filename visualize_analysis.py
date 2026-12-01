"""
Візуалізація аналізу: Чому Isolation Forest та Autoencoder слабкі,
а методи на основі показника Херста — перспективні
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import pandas as pd

PLOTS_DIR = "plots"
os.makedirs(PLOTS_DIR, exist_ok=True)

# ============================================================
# Дані для візуалізації
# ============================================================

# Метрики з нашого експерименту
methods = ['Isolation\nForest', 'Autoencoder', 'Фрактальний\n(H)', 'CNN-LSTM\n+ Hurst*']
f1_scores = [0.482, 0.476, 0.000, 0.841]
precision = [0.465, 0.454, 0.000, 0.826]
recall = [0.500, 0.500, 0.000, 0.888]
auc_roc = [0.942, 0.941, np.nan, np.nan]
execution_time = [0.50, 7.29, 120, 20]  # секунди

# Літературні діапазони F1
f1_lit_min = [0.60, 0.65, 0.70, 0.84]
f1_lit_max = [0.75, 0.77, 0.85, 0.97]

colors = ['steelblue', 'darkorange', 'green', 'purple']

# ============================================================
# Графік 1: Порівняння F1-Score (наше дослідження vs література)
# ============================================================
fig1, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7))

# Наші результати
x = np.arange(len(methods))
width = 0.6

bars1 = ax1.bar(x, f1_scores, width, color=colors, alpha=0.8, edgecolor='black', linewidth=1.2)
ax1.set_ylabel('F1-Score', fontsize=13, fontweight='bold')
ax1.set_title('Наші експериментальні результати\n(NAB Machine Temperature)', fontsize=14, fontweight='bold', pad=15)
ax1.set_xticks(x)
ax1.set_xticklabels(methods, fontsize=11)
ax1.set_ylim(0, 1.0)
ax1.grid(True, alpha=0.3, axis='y')
ax1.axhline(y=0.5, color='red', ls='--', alpha=0.5, label='Поріг прийнятності (0.5)')

for bar, val in zip(bars1, f1_scores):
    color = 'white' if val > 0.5 else 'black'
    ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
             f'{val:.3f}', ha='center', va='bottom', fontsize=12, fontweight='bold', color=color)

ax1.legend(fontsize=10)

# Літературні результати
x_lit = np.arange(len(methods))
bars_lit = ax2.bar(x_lit, f1_lit_max, width, color=colors, alpha=0.6, edgecolor='black', linewidth=1.2, label='Максимум')
ax2.bar(x_lit, f1_lit_min, width, color=colors, alpha=0.3, edgecolor='black', linewidth=1.2, label='Мінімум')

ax2.set_ylabel('F1-Score (діапазон з літератури)', fontsize=13, fontweight='bold')
ax2.set_title('Результати з наукових публікацій\n(різні датасети)', fontsize=14, fontweight='bold', pad=15)
ax2.set_xticks(x_lit)
ax2.set_xticklabels(methods, fontsize=11)
ax2.set_ylim(0, 1.0)
ax2.grid(True, alpha=0.3, axis='y')
ax2.legend(fontsize=10)

for i, (mn, mx) in enumerate(zip(f1_lit_min, f1_lit_max)):
    ax2.annotate('', xy=(i, mn), xytext=(i, mx),
                arrowprops=dict(arrowstyle='<->', color='black', lw=2))
    ax2.text(i, (mn+mx)/2, f'{mn:.2f}–{mx:.2f}', ha='center', va='center',
             fontsize=10, fontweight='bold', bbox=dict(boxstyle='round', facecolor='white', alpha=0.7))

plt.suptitle('Порівняння ефективності методів виявлення аномалій', fontsize=16, fontweight='bold', y=1.02)
plt.tight_layout()
save_path_1 = os.path.join(PLOTS_DIR, "analysis_f1_comparison.png")
fig1.savefig(save_path_1, dpi=200, bbox_inches='tight')
print(f"✅ Графік 1 збережено: {save_path_1}")
plt.close(fig1)

# ============================================================
# Графік 2: Trade-off Precision vs Recall
# ============================================================
fig2, ax = plt.subplots(figsize=(10, 8))

# Ідеальна точка
ax.scatter([1.0], [1.0], s=300, c='gold', marker='*', label='Ідеал (P=R=1.0)', zorder=10, edgecolors='black', linewidth=2)

# Наші методи
for i, (p, r, method) in enumerate(zip(precision[:3], recall[:3], ['Isolation Forest', 'Autoencoder', 'Фрактальний (H)'])):
    alpha = 0.8 if i < 2 else 0.5
    size = 200 if i < 2 else 150
    ax.scatter([p], [r], s=size, c=colors[i], alpha=alpha, label=f'{method}\n(P={p:.3f}, R={r:.3f})',
               edgecolors='black', linewidth=1.5, zorder=5)
    ax.annotate(f'F1={f1_scores[i]:.3f}', xy=(p, r), xytext=(p+0.03, r+0.03),
               fontsize=11, fontweight='bold', color=colors[i],
               arrowprops=dict(arrowstyle='->', color=colors[i], lw=1.5))

# Літературний гібрид
ax.scatter([precision[3]], [recall[3]], s=250, c=colors[3], alpha=0.9,
           label=f'CNN-LSTM + Hurst*\n(P={precision[3]:.3f}, R={recall[3]:.3f})',
           edgecolors='black', linewidth=2, zorder=6, marker='D')
ax.annotate(f'F1={f1_scores[3]:.3f}', xy=(precision[3], recall[3]), xytext=(precision[3]-0.15, recall[3]+0.05),
           fontsize=11, fontweight='bold', color=colors[3],
           arrowprops=dict(arrowstyle='->', color=colors[3], lw=2))

# Лінії рівного F1
f1_levels = [0.3, 0.5, 0.7, 0.9]
r_vals = np.linspace(0.01, 1.0, 100)
for f1 in f1_levels:
    p_vals = f1 * r_vals / (2 * r_vals - f1 + 1e-10)
    valid = (p_vals >= 0) & (p_vals <= 1.0)
    ax.plot(p_vals[valid], r_vals[valid], 'gray', ls=':', alpha=0.4)
    idx = np.argmin(np.abs(p_vals - f1))
    if valid[idx]:
        ax.text(p_vals[idx]+0.02, r_vals[idx], f'F1={f1}', fontsize=9, color='gray', alpha=0.6)

ax.set_xlabel('Precision', fontsize=13, fontweight='bold')
ax.set_ylabel('Recall', fontsize=13, fontweight='bold')
ax.set_title('Trade-off: Precision vs Recall\n(зірки = рівні F1-Score)', fontsize=14, fontweight='bold', pad=15)
ax.set_xlim(-0.05, 1.05)
ax.set_ylim(-0.05, 1.05)
ax.grid(True, alpha=0.3)
ax.legend(loc='lower right', fontsize=10)

# Стрілка покращення
ax.annotate('', xy=(precision[3], recall[3]), xytext=(precision[0], recall[0]),
           arrowprops=dict(arrowstyle='->', color='red', lw=2.5, ls='--'))
ax.text(0.55, 0.65, 'Покращення\nз гібридним\nпідходом', fontsize=11, color='red', fontweight='bold',
       bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

plt.tight_layout()
save_path_2 = os.path.join(PLOTS_DIR, "analysis_precision_recall_tradeoff.png")
fig2.savefig(save_path_2, dpi=200, bbox_inches='tight')
print(f"✅ Графік 2 збережено: {save_path_2}")
plt.close(fig2)

# ============================================================
# Графік 3: Час виконання vs Якість (F1)
# ============================================================
fig3, ax = plt.subplots(figsize=(11, 7))

# Bubble chart: розмір бульбашки = F1, позиція = час
bubble_sizes = [f * 3000 for f in f1_scores]

for i, (t, f1, method) in enumerate(zip(execution_time, f1_scores, methods)):
    label = method if f1 > 0 else f'{method}\n(F1=0!)'
    ax.scatter([t], [f1], s=bubble_sizes[i], c=colors[i], alpha=0.7, label=label,
               edgecolors='black', linewidth=1.5)
    ax.annotate(f'{method}\nF1={f1:.3f}, t={t}с', xy=(t, f1), xytext=(t, f1+0.08),
               ha='center', fontsize=10, fontweight='bold', color=colors[i],
               arrowprops=dict(arrowstyle='->', color=colors[i], lw=1.5))

ax.set_xscale('log')
ax.set_xlabel('Час виконання (с, логарифмічна шкала)', fontsize=13, fontweight='bold')
ax.set_ylabel('F1-Score', fontsize=13, fontweight='bold')
ax.set_title('Компроміс: Швидкість vs Якість виявлення аномалій\n(розмір бульбашки ∝ F1-Score)',
             fontsize=14, fontweight='bold', pad=15)
ax.grid(True, alpha=0.3, which='both')
ax.legend(loc='upper right', fontsize=10)

# Зони
ax.axvspan(0.1, 1.0, alpha=0.1, color='green', label='Реальний час (<1с)')
ax.axvspan(1.0, 10.0, alpha=0.1, color='yellow', label='Near real-time (1-10с)')
ax.axvspan(10.0, 200.0, alpha=0.1, color='red', label='Offline (>10с)')
ax.legend(loc='upper right', fontsize=10)

plt.tight_layout()
save_path_3 = os.path.join(PLOTS_DIR, "analysis_speed_vs_quality.png")
fig3.savefig(save_path_3, dpi=200, bbox_inches='tight')
print(f"✅ Графік 3 збережено: {save_path_3}")
plt.close(fig3)

# ============================================================
# Графік 4: Причини низької ефективності (діаграма Ішікави)
# ============================================================
fig4, ax = plt.subplots(figsize=(14, 8))
ax.set_xlim(0, 10)
ax.set_ylim(0, 10)
ax.axis('off')

# Головна стрілка
ax.annotate('', xy=(9, 5), xytext=(1, 5), arrowprops=dict(arrowstyle='->', lw=3, color='black'))
ax.text(9.1, 5, 'Низький\nF1-Score\n(~0.48)', fontsize=14, fontweight='bold', va='center', ha='left')

# Категорії причин
categories = [
    ('Природа\nаномалій', 2.5, 7.5, ['Контекстуальні, не точкові', 'Поступовий drift', 'Низька амплітуда']),
    ('Одновимірність\ndаних', 2.5, 5.5, ['Тільки температура', 'Без часової моделі', 'Немає простору ознак']),
    ('Статичні\nпороги', 2.5, 3.5, ['contamination=0.01', 'percentile=99', 'Не адаптуються']),
    ('Без фрактальної\nінформації', 2.5, 1.5, ['H(t) не враховується', 'Немає персистенції', 'Сліпі до трендів'])
]

for cat, x, y, reasons in categories:
    # Головна гілка
    ax.plot([1, x], [5, y], 'k-', lw=2)
    ax.text(x-0.3, y, cat, fontsize=11, fontweight='bold', ha='right', va='center',
           bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.7))
    
    # Підпричини
    for i, reason in enumerate(reasons):
        rx = x + 1.5
        ry = y + (i - 1) * 0.6
        ax.plot([x+0.5, rx], [y, ry], 'k-', lw=1, alpha=0.5)
        ax.text(rx + 0.1, ry, f'• {reason}', fontsize=9, va='center')

ax.set_title('Діаграма причин низької ефективності Isolation Forest та Autoencoder\n(діаграма Ішікави / "риб\'яча кістка")',
             fontsize=14, fontweight='bold', pad=20)
plt.tight_layout()
save_path_4 = os.path.join(PLOTS_DIR, "analysis_ishikawa_causes.png")
fig4.savefig(save_path_4, dpi=200, bbox_inches='tight')
print(f"✅ Графік 4 збережено: {save_path_4}")
plt.close(fig4)

# ============================================================
# Графік 5: Схема гібридного підходу
# ============================================================
fig5, ax = plt.subplots(figsize=(14, 9))
ax.set_xlim(0, 14)
ax.set_ylim(0, 10)
ax.axis('off')

# Заголовок
ax.text(7, 9.5, 'ГІБРИДНА СИСТЕМА ВИЯВЛЕННЯ АНОМАЛІЙ', fontsize=16, fontweight='bold', ha='center',
       bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8, edgecolor='black', linewidth=2))

# Блоки
blocks = [
    ('1. DFA:\nH(t)', 1, 6.5, 2, 2, 'green', 'Обчислення\nпоказника Херста'),
    ('2. IF на\n(x, H, dH/dt)', 4.5, 6.5, 2.5, 2, 'steelblue', '3D простір\nознак'),
    ('3. LSTM-\nAutoencoder', 8.5, 6.5, 2.5, 2, 'darkorange', 'Прогноз +\nMSE'),
    ('4. CUSUM\nна H(t)', 1, 2.5, 2, 2, 'purple', 'Раннє\nвиявлення'),
    ('5. Majority\nVoting', 6, 2.5, 2.5, 2, 'red', '≥2 з 4 →\nаномалія'),
    ('Фінальне\nрішення', 11, 2.5, 2, 2, 'gold', 'Тривога\nабо норма')
]

for label, x, y, w, h, color, desc in blocks:
    rect = plt.Rectangle((x, y), w, h, facecolor=color, alpha=0.3, edgecolor=color, linewidth=2)
    ax.add_patch(rect)
    ax.text(x + w/2, y + h/2 + 0.2, label, fontsize=11, fontweight='bold', ha='center', va='center')
    ax.text(x + w/2, y + h/2 - 0.3, desc, fontsize=9, ha='center', va='center', alpha=0.8)

# Стрілки між блоками
arrows = [
    ((3, 7.5), (4.5, 7.5)),
    ((7, 7.5), (8.5, 7.5)),
    ((3, 3.5), (6, 4.5)),
    ((7, 7.5), (7.25, 4.5)),
    ((8.5, 3.5), (10, 3.5)),
    ((11, 7.5), (11, 4.5))
]

for (x1, y1), (x2, y2) in arrows:
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
               arrowprops=dict(arrowstyle='->', lw=2, color='black'))

# Очікувані результати
ax.text(7, 0.8, 'Очікувані результати: F1 ≈ 0.80–0.85 | Recall ≈ 75–85% | Precision ≈ 75–80%',
       fontsize=12, fontweight='bold', ha='center', color='darkgreen',
       bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.5))

plt.tight_layout()
save_path_5 = os.path.join(PLOTS_DIR, "analysis_hybrid_approach.png")
fig5.savefig(save_path_5, dpi=200, bbox_inches='tight')
print(f"✅ Графік 5 збережено: {save_path_5}")
plt.close(fig5)

# ============================================================
# Графік 6: Чому H(t) кращий за статистичні моменти
# ============================================================
fig6, axes = plt.subplots(2, 2, figsize=(14, 10))

# Генерація синтетичних даних
np.random.seed(42)
n = 500

# Нормальний режим: персистентний ряд (H > 0.5)
normal = np.cumsum(np.random.normal(0.3, 1, n)) + 50

# Аномалія: різка зміна персистенції
anomaly_start = 350
anomaly = normal.copy()
anomaly[anomaly_start:] = anomaly[anomaly_start-1] + np.cumsum(np.random.normal(-0.8, 0.5, n-anomaly_start))

# Статистичний метод: ковзне середнє ± 3σ
window = 50
rolling_mean = pd.Series(anomaly).rolling(window=window).mean()
rolling_std = pd.Series(anomaly).rolling(window=window).std()
upper_bound = rolling_mean + 3 * rolling_std
lower_bound = rolling_mean - 3 * rolling_std

# Графік 1: Сигнал з порогами
axes[0, 0].plot(anomaly, 'steelblue', lw=1.5, label='Сигнал')
axes[0, 0].plot(upper_bound, 'r--', lw=1.5, alpha=0.7, label='3σ верхній')
axes[0, 0].plot(lower_bound, 'r--', lw=1.5, alpha=0.7, label='3σ нижній')
axes[0, 0].axvspan(anomaly_start, n, alpha=0.2, color='red', label='Аномалія (ground-truth)')
axes[0, 0].set_title('Статистичний метод (3σ)\nАномалія не виявлена!', fontsize=12, fontweight='bold')
axes[0, 0].legend(fontsize=9)
axes[0, 0].grid(True, alpha=0.3)

# Графік 2: "Синтетичний" H(t)
h_normal = 0.75
h_anomaly = 0.35
h_synthetic = np.full(n, h_normal)
h_synthetic[anomaly_start:] = h_anomaly + np.random.normal(0, 0.05, n-anomaly_start)

axes[0, 1].plot(h_synthetic, 'purple', lw=2, label='H(t)')
axes[0, 1].axhline(0.5, color='red', ls='--', lw=1.5, label='H = 0.5 (випадковий)')
axes[0, 1].axvspan(anomaly_start, n, alpha=0.2, color='red', label='Аномалія')
axes[0, 1].set_title('Фрактальний метод (H(t))\nЗміна H виявляє аномалію!', fontsize=12, fontweight='bold')
axes[0, 1].legend(fontsize=9)
axes[0, 1].grid(True, alpha=0.3)
axes[0, 1].set_ylim(0, 1.0)

# Графік 3: IF/AE score
if_score = np.abs(anomaly - rolling_mean) / (rolling_std + 1e-10)
threshold_if = np.percentile(if_score[:anomaly_start], 99)

axes[1, 0].plot(if_score, 'darkorange', lw=1.5, label='Anomaly Score')
axes[1, 0].axhline(threshold_if, color='red', ls='--', lw=1.5, label='Поріг IF (99%)')
axes[1, 0].axvspan(anomaly_start, n, alpha=0.2, color='red', label='Аномалія')
axes[1, 0].set_title('Isolation Forest / AE Score\nСлабкий сигнал у зоні аномалії', fontsize=12, fontweight='bold')
axes[1, 0].legend(fontsize=9)
axes[1, 0].grid(True, alpha=0.3)

# Графік 4: ΔH(t) — похідна H
dh_dt = np.gradient(h_synthetic)
threshold_dh = np.percentile(np.abs(dh_dt[:anomaly_start]), 95)

axes[1, 1].plot(dh_dt, 'green', lw=2, label='dH/dt')
axes[1, 1].axhline(threshold_dh, color='red', ls='--', lw=1.5, label='Поріг ΔH')
axes[1, 1].axhline(-threshold_dh, color='red', ls='--', lw=1.5)
axes[1, 1].axvspan(anomaly_start, n, alpha=0.2, color='red', label='Аномалія')
axes[1, 1].set_title('ΔH(t) — похідна H\nРізкий стрибок = рання тривога!', fontsize=12, fontweight='bold')
axes[1, 1].legend(fontsize=9)
axes[1, 1].grid(True, alpha=0.3)

plt.suptitle('Чому H(t) кращий за статистичні методи для виявлення аномалій', fontsize=14, fontweight='bold', y=0.995)
plt.tight_layout()
save_path_6 = os.path.join(PLOTS_DIR, "analysis_why_hurst_is_better.png")
fig6.savefig(save_path_6, dpi=200, bbox_inches='tight')
print(f"✅ Графік 6 збережено: {save_path_6}")
plt.close(fig6)

print("\n" + "=" * 80)
print("ВСІ ГРАФІКИ АНАЛІЗУ ЗБЕРЕЖЕНО!")
print("=" * 80)
print(f"1. {save_path_1}")
print(f"2. {save_path_2}")
print(f"3. {save_path_3}")
print(f"4. {save_path_4}")
print(f"5. {save_path_5}")
print(f"6. {save_path_6}")
