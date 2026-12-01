"""
Порівняння методів Isolation Forest та Autoencoder для виявлення аномалій
на реальному датасеті NAB Machine Temperature System Failure

Методи:
1. Isolation Forest — ансамблевий метод на основі випадкових дерев
2. Autoencoder — нейронна мережа для реконструкції з виявленням аномалій за MSE

Вихідні дані:
- NAB Machine Temperature: ~22 700 точок, 4 ground-truth події відмови
"""

import os
import time
import numpy as np
import pandas as pd
import requests
import io
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    precision_score, recall_score, f1_score,
    accuracy_score, roc_auc_score, confusion_matrix
)

import tensorflow as tf
tf.get_logger().setLevel('ERROR')
from keras.models import Model, load_model
from keras.layers import Input, Dense, Dropout
from keras.callbacks import EarlyStopping
from keras.regularizers import l2

# ============================================================
# Налаштування
# ============================================================
PLOTS_DIR = "plots"
os.makedirs(PLOTS_DIR, exist_ok=True)

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)
tf.random.set_seed(RANDOM_STATE)

print("=" * 80)
print("ПОРІВНЯННЯ: Isolation Forest vs Autoencoder")
print("Датасет: NAB Machine Temperature System Failure")
print("=" * 80)

# ============================================================
# 1. Завантаження даних NAB
# ============================================================
print("\n[1/6] Завантаження датасету NAB Machine Temperature...")
url = "https://raw.githubusercontent.com/numenta/NAB/master/data/realKnownCause/machine_temperature_system_failure.csv"
df_raw = pd.read_csv(io.StringIO(requests.get(url).text))

timestamps = df_raw["timestamp"].values
data = df_raw["value"].values.astype(np.float64).reshape(-1, 1)
n_samples = len(data)
t = np.arange(n_samples)

print(f"  Кількість точок: {n_samples}")
print(f"  Період: {timestamps[0]} — {timestamps[-1]}")
print(f"  Діапазон температури: [{data.min():.2f}, {data.max():.2f}] °C")

# ============================================================
# 2. Ground-truth аномалії
# ============================================================
gt_timestamps = [
    "2013-12-11 06:00:00",
    "2013-12-16 17:25:00",
    "2014-01-28 13:55:00",
    "2014-02-08 14:30:00"
]

ts_dt = pd.to_datetime(timestamps)
gt_indices = []
for ts_str in gt_timestamps:
    target = pd.to_datetime(ts_str)
    idx = np.argmin(np.abs(ts_dt - target))
    gt_indices.append(idx)
gt_indices = np.array(gt_indices)

# Створення бінарної мітки: 1 = аномалія (в межах tolerance), 0 = норма
tolerance = 120  # ±120 точок ≈ ±10 годин
y_true = np.zeros(n_samples, dtype=int)
for gt_idx in gt_indices:
    start = max(0, gt_idx - tolerance)
    end = min(n_samples, gt_idx + tolerance)
    y_true[start:end] = 1

n_gt_anomalies = y_true.sum()
print(f"\n  Ground-truth аномалій: {n_gt_anomalies} точок ({n_gt_anomalies/n_samples*100:.2f}%)")
print(f"  Ground-truth подій: {len(gt_timestamps)}")

# ============================================================
# 3. Підготовка даних
# ============================================================
print("\n[2/6] Підготовка даних...")
scaler = StandardScaler()
X_scaled = scaler.fit_transform(data)

# Розділення на train/test (перші 70% — навчання, решта — тест)
split_idx = int(n_samples * 0.7)
X_train = X_scaled[:split_idx]
X_test = X_scaled[split_idx:]
y_test = y_true[split_idx:]
t_test = t[split_idx:]
timestamps_test = timestamps[split_idx:]

print(f"  Train: {len(X_train)} точок")
print(f"  Test:  {len(X_test)} точок (аномалій: {y_test.sum()})")

# ============================================================
# 4. Isolation Forest
# ============================================================
print("\n[3/6] Навчання Isolation Forest...")
start_time = time.time()

iso_forest = IsolationForest(
    n_estimators=200,
    contamination=0.01,
    max_samples='auto',
    random_state=RANDOM_STATE,
    n_jobs=-1
)
iso_forest.fit(X_train)

# Передбачення: -1 = аномалія, 1 = норма
iso_pred_raw = iso_forest.predict(X_test)
iso_scores = -iso_forest.score_samples(X_test)  # вищий score = більш аномальний

iso_pred_binary = (iso_pred_raw == -1).astype(int)

iso_time = time.time() - start_time
print(f"  Час навчання+передбачення: {iso_time:.2f} с")
print(f"  Виявлено аномалій: {iso_pred_binary.sum()} ({iso_pred_binary.sum()/len(X_test)*100:.2f}%)")

# ============================================================
# 5. Autoencoder
# ============================================================
print("\n[4/6] Навчання Autoencoder...")
start_time = time.time()

input_dim = X_train.shape[1]

# Архітектура: Encoder → Bottleneck → Decoder
inputs = Input(shape=(input_dim,))
encoded = Dense(64, activation='relu', kernel_regularizer=l2(1e-5))(inputs)
encoded = Dropout(0.2)(encoded)
encoded = Dense(32, activation='relu', kernel_regularizer=l2(1e-5))(encoded)
encoded = Dropout(0.2)(encoded)
bottleneck = Dense(16, activation='relu', name='bottleneck')(encoded)

decoded = Dense(32, activation='relu', kernel_regularizer=l2(1e-5))(bottleneck)
decoded = Dropout(0.2)(decoded)
decoded = Dense(64, activation='relu', kernel_regularizer=l2(1e-5))(decoded)
decoded = Dropout(0.2)(decoded)
outputs = Dense(input_dim, activation='linear')(decoded)

autoencoder = Model(inputs, outputs)
autoencoder.compile(optimizer='adam', loss='mse')

early_stop = EarlyStopping(
    monitor='val_loss',
    patience=10,
    restore_best_weights=True,
    verbose=0
)

history = autoencoder.fit(
    X_train, X_train,
    epochs=100,
    batch_size=64,
    validation_split=0.15,
    callbacks=[early_stop],
    verbose=0
)

# Обчислення MSE на тестових даних
X_reconstructed = autoencoder.predict(X_test, verbose=0)
ae_mse = np.mean((X_test - X_reconstructed) ** 2, axis=1)

# Вибір порогу за percentile (калібруємо на normal даних train)
train_recon = autoencoder.predict(X_train, verbose=0)
train_mse = np.mean((X_train - train_recon) ** 2, axis=1)

# Порог: 99-й percentile MSE на навчальних даних
threshold_percentile = 99
ae_threshold = np.percentile(train_mse, threshold_percentile)
ae_pred_binary = (ae_mse > ae_threshold).astype(int)

ae_time = time.time() - start_time
print(f"  Час навчання+передбачення: {ae_time:.2f} с")
print(f"  Epochs: {len(history.history['loss'])}")
print(f"  Final train loss: {history.history['loss'][-1]:.6f}")
print(f"  Поріг MSE (p{threshold_percentile}): {ae_threshold:.6f}")
print(f"  Виявлено аномалій: {ae_pred_binary.sum()} ({ae_pred_binary.sum()/len(X_test)*100:.2f}%)")

# ============================================================
# 6. Обчислення метрик
# ============================================================
print("\n[5/6] Обчислення метрик якості...")

def compute_all_metrics(y_true_arr, y_pred_arr, scores_arr, method_name):
    """Обчислення повного набору метрик."""
    cm = confusion_matrix(y_true_arr, y_pred_arr)
    tn, fp, fn, tp = cm.ravel() if cm.size == 4 else (0, 0, 0, 0)

    precision = precision_score(y_true_arr, y_pred_arr, zero_division=0)
    recall = recall_score(y_true_arr, y_pred_arr, zero_division=0)
    f1 = f1_score(y_true_arr, y_pred_arr, zero_division=0)
    accuracy = accuracy_score(y_true_arr, y_pred_arr)

    try:
        auc_roc = roc_auc_score(y_true_arr, scores_arr)
    except ValueError:
        auc_roc = np.nan

    return {
        "Method": method_name,
        "TP": int(tp), "FP": int(fp), "FN": int(fn), "TN": int(tn),
        "Precision": precision,
        "Recall": recall,
        "F1-Score": f1,
        "Accuracy": accuracy,
        "AUC-ROC": auc_roc,
        "Detected Anomalies": int(y_pred_arr.sum()),
        "Anomaly Rate (%)": y_pred_arr.sum() / len(y_pred_arr) * 100
    }

# Isolation Forest metrics
iso_scores_normalized = (iso_scores - iso_scores.min()) / (iso_scores.max() - iso_scores.min() + 1e-10)
iso_metrics = compute_all_metrics(y_test, iso_pred_binary, iso_scores_normalized, "Isolation Forest")

# Autoencoder metrics
ae_scores_normalized = (ae_mse - ae_mse.min()) / (ae_mse.max() - ae_mse.min() + 1e-10)
ae_metrics = compute_all_metrics(y_test, ae_pred_binary, ae_scores_normalized, "Autoencoder")

metrics_df = pd.DataFrame([iso_metrics, ae_metrics])

print("\n" + "=" * 80)
print("ПОРЕДНЯ ТАБЛИЦЯ МЕТРИК")
print("=" * 80)
for col in metrics_df.columns:
    if col == "Method":
        print(f"\n{col}:")
        for _, row in metrics_df.iterrows():
            print(f"  {row['Method']}: {row[col]}")
    else:
        print(f"\n{col}:")
        for _, row in metrics_df.iterrows():
            val = row[col]
            if isinstance(val, float):
                print(f"  {row['Method']}: {val:.4f}")
            else:
                print(f"  {row['Method']}: {val}")

# Збереження таблиці
metrics_df.to_csv(os.path.join(PLOTS_DIR, "if_ae_comparison_metrics.csv"), index=False, encoding='utf-8-sig')
print(f"\n✅ Таблицю метрик збережено: {PLOTS_DIR}/if_ae_comparison_metrics.csv")

# ============================================================
# 7. Візуалізація
# ============================================================
print("\n[6/6] Створення графіків порівняння...")

# ---- Графік 1: Порівняння виявлення аномалій (обидва методи) ----
fig1, axes = plt.subplots(3, 1, figsize=(16, 12), sharex=True)

# Сирі дані
axes[0].plot(t_test, data[split_idx:].flatten(), color='steelblue', lw=0.7, alpha=0.8, label='Температура')
axes[0].set_ylabel('Температура (°C)', fontsize=12)
axes[0].set_title('Вхідні дані (тестовий набір)', fontsize=13, fontweight='bold')
axes[0].legend(loc='upper left', fontsize=10)
axes[0].grid(True, alpha=0.3)

# Isolation Forest
axes[1].plot(t_test, data[split_idx:].flatten(), color='steelblue', lw=0.7, alpha=0.5, label='Температура')
axes[1].scatter(
    t_test[iso_pred_binary == 1],
    data[split_idx:][iso_pred_binary == 1].flatten(),
    color='red', s=20, zorder=5, alpha=0.8,
    label=f'Аномалії IF: {iso_pred_binary.sum()} ({iso_metrics["Precision"]*100:.1f}% precision)'
)
# Ground-truth зона
for gt_idx in gt_indices:
    if split_idx <= gt_idx < split_idx + len(t_test):
        rel_idx = gt_idx - split_idx
        axes[1].axvspan(t_test[rel_idx] - tolerance, t_test[rel_idx] + tolerance,
                        color='yellow', alpha=0.15, label='Ground-truth' if gt_idx == gt_indices[0] else '')
axes[1].set_ylabel('Температура (°C)', fontsize=12)
axes[1].set_title(f'Isolation Forest (F1={iso_metrics["F1-Score"]:.3f}, Recall={iso_metrics["Recall"]*100:.1f}%)',
                  fontsize=13, fontweight='bold')
axes[1].legend(loc='upper left', fontsize=9)
axes[1].grid(True, alpha=0.3)

# Autoencoder
axes[2].plot(t_test, data[split_idx:].flatten(), color='steelblue', lw=0.7, alpha=0.5, label='Температура')
axes[2].scatter(
    t_test[ae_pred_binary == 1],
    data[split_idx:][ae_pred_binary == 1].flatten(),
    color='orange', s=20, zorder=5, alpha=0.8,
    label=f'Аномалії AE: {ae_pred_binary.sum()} ({ae_metrics["Precision"]*100:.1f}% precision)'
)
for gt_idx in gt_indices:
    if split_idx <= gt_idx < split_idx + len(t_test):
        rel_idx = gt_idx - split_idx
        axes[2].axvspan(t_test[rel_idx] - tolerance, t_test[rel_idx] + tolerance,
                        color='yellow', alpha=0.15, label='Ground-truth' if gt_idx == gt_indices[0] else '')
axes[2].set_xlabel('Часовий відлік (t)', fontsize=12)
axes[2].set_ylabel('Температура (°C)', fontsize=12)
axes[2].set_title(f'Autoencoder (F1={ae_metrics["F1-Score"]:.3f}, Recall={ae_metrics["Recall"]*100:.1f}%)',
                  fontsize=13, fontweight='bold')
axes[2].legend(loc='upper left', fontsize=9)
axes[2].grid(True, alpha=0.3)

plt.suptitle('Порівняння: Isolation Forest vs Autoencoder на NAB Machine Temperature',
             fontsize=15, fontweight='bold', y=0.995)
plt.tight_layout()
save_path_1 = os.path.join(PLOTS_DIR, "if_ae_comparison_detection.png")
fig1.savefig(save_path_1, dpi=200, bbox_inches='tight')
print(f"  ✅ Графік 1 збережено: {save_path_1}")
plt.close(fig1)

# ---- Графік 2: Розподіл score та поріг ----
fig2, axes = plt.subplots(1, 2, figsize=(14, 6))

# Isolation Forest score distribution
axes[0].hist(iso_scores_normalized[y_test == 0], bins=100, alpha=0.6, color='steelblue',
             label='Нормальні точки', density=True)
axes[0].hist(iso_scores_normalized[y_test == 1], bins=100, alpha=0.6, color='red',
             label='Ground-truth аномалії', density=True)
# Поріг Isolation Forest
iso_threshold_val = np.percentile(iso_scores, 99)
iso_threshold_norm = (iso_threshold_val - iso_scores.min()) / (iso_scores.max() - iso_scores.min() + 1e-10)
axes[0].axvline(iso_threshold_norm, color='darkred', ls='--', lw=2, label='Поріг IF (99%)')
axes[0].set_xlabel('Нормалізований Anomaly Score', fontsize=12)
axes[0].set_ylabel('Щільність', fontsize=12)
axes[0].set_title(f'Isolation Forest: розподіл score\nAUC-ROC = {iso_metrics["AUC-ROC"]:.4f}', fontsize=13)
axes[0].legend(fontsize=10)
axes[0].grid(True, alpha=0.3)

# Autoencoder MSE distribution
axes[1].hist(ae_mse[y_test == 0], bins=100, alpha=0.6, color='steelblue',
             label='Нормальні точки', density=True)
axes[1].hist(ae_mse[y_test == 1], bins=100, alpha=0.6, color='orange',
             label='Ground-truth аномалії', density=True)
axes[1].axvline(ae_threshold, color='darkorange', ls='--', lw=2, label=f'Поріг AE (p{threshold_percentile})')
axes[1].set_xlabel('MSE реконструкції', fontsize=12)
axes[1].set_ylabel('Щільність', fontsize=12)
axes[1].set_title(f'Autoencoder: розподіл MSE\nAUC-ROC = {ae_metrics["AUC-ROC"]:.4f}', fontsize=13)
axes[1].legend(fontsize=10)
axes[1].grid(True, alpha=0.3)

plt.suptitle('Розподіл anomaly score: Isolation Forest vs Autoencoder', fontsize=14, fontweight='bold')
plt.tight_layout()
save_path_2 = os.path.join(PLOTS_DIR, "if_ae_score_distributions.png")
fig2.savefig(save_path_2, dpi=200, bbox_inches='tight')
print(f"  ✅ Графік 2 збережено: {save_path_2}")
plt.close(fig2)

# ---- Графік 3: Confusion Matrix ----
fig3, axes = plt.subplots(1, 2, figsize=(12, 5))

# Isolation Forest CM
cm_iso = confusion_matrix(y_test, iso_pred_binary)
im0 = axes[0].imshow(cm_iso, interpolation='nearest', cmap='Blues')
axes[0].set_title(f'Isolation Forest\nF1={iso_metrics["F1-Score"]:.3f}', fontsize=13)
axes[0].set_xlabel('Передбачення', fontsize=11)
axes[0].set_ylabel('Істина', fontsize=11)
tick_labels = ['Норма (0)', 'Аномалія (1)']
axes[0].set_xticks([0, 1])
axes[0].set_yticks([0, 1])
axes[0].set_xticklabels(tick_labels)
axes[0].set_yticklabels(tick_labels)
for i in range(2):
    for j in range(2):
        axes[0].text(j, i, f'{cm_iso[i, j]}', ha='center', va='center',
                     fontsize=18, fontweight='bold',
                     color='white' if cm_iso[i, j] > cm_iso.max() / 2 else 'black')
axes[0].set_xlim(-0.5, 1.5)
axes[0].set_ylim(1.5, -0.5)

# Autoencoder CM
cm_ae = confusion_matrix(y_test, ae_pred_binary)
im1 = axes[1].imshow(cm_ae, interpolation='nearest', cmap='Oranges')
axes[1].set_title(f'Autoencoder\nF1={ae_metrics["F1-Score"]:.3f}', fontsize=13)
axes[1].set_xlabel('Передбачення', fontsize=11)
for i in range(2):
    for j in range(2):
        axes[1].text(j, i, f'{cm_ae[i, j]}', ha='center', va='center',
                     fontsize=18, fontweight='bold',
                     color='white' if cm_ae[i, j] > cm_ae.max() / 2 else 'black')
axes[1].set_xticks([0, 1])
axes[1].set_yticks([0, 1])
axes[1].set_xticklabels(tick_labels)
axes[1].set_yticklabels(tick_labels)
axes[1].set_xlim(-0.5, 1.5)
axes[1].set_ylim(1.5, -0.5)

plt.suptitle('Матриці плутанини (Confusion Matrices)', fontsize=14, fontweight='bold')
plt.tight_layout()
save_path_3 = os.path.join(PLOTS_DIR, "if_ae_confusion_matrices.png")
fig3.savefig(save_path_3, dpi=200, bbox_inches='tight')
print(f"  ✅ Графік 3 збережено: {save_path_3}")
plt.close(fig3)

# ---- Графік 4: Bar chart порівняння метрик ----
fig4, ax = plt.subplots(figsize=(12, 7))

metrics_to_plot = ['Precision', 'Recall', 'F1-Score', 'Accuracy', 'AUC-ROC']
x = np.arange(len(metrics_to_plot))
width = 0.35

iso_values = [iso_metrics[m] for m in metrics_to_plot]
ae_values = [ae_metrics[m] for m in metrics_to_plot]

bars1 = ax.bar(x - width/2, iso_values, width, label='Isolation Forest', color='steelblue', alpha=0.85)
bars2 = ax.bar(x + width/2, ae_values, width, label='Autoencoder', color='darkorange', alpha=0.85)

ax.set_ylabel('Значення метрики', fontsize=12)
ax.set_title('Порівняння якості виявлення аномалій', fontsize=14, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(metrics_to_plot, fontsize=11)
ax.legend(fontsize=11)
ax.set_ylim(0, 1.05)
ax.grid(True, alpha=0.3, axis='y')

# Додавання значень на стовпці
for bar, val in zip(bars1, iso_values):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
            f'{val:.3f}', ha='center', va='bottom', fontsize=9, fontweight='bold')
for bar, val in zip(bars2, ae_values):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
            f'{val:.3f}', ha='center', va='bottom', fontsize=9, fontweight='bold')

plt.tight_layout()
save_path_4 = os.path.join(PLOTS_DIR, "if_ae_metrics_bar_chart.png")
fig4.savefig(save_path_4, dpi=200, bbox_inches='tight')
print(f"  ✅ Графік 4 збережено: {save_path_4}")
plt.close(fig4)

# ---- Графік 5: Learning curve Autoencoder ----
fig5, ax = plt.subplots(figsize=(10, 5))
ax.plot(history.history['loss'], 'b-', lw=2, label='Train loss')
ax.plot(history.history['val_loss'], 'r--', lw=2, label='Validation loss')
ax.set_xlabel('Epoch', fontsize=12)
ax.set_ylabel('MSE Loss', fontsize=12)
ax.set_title(f'Autoencoder: крива навчання ({len(history.history["loss"])} epochs)', fontsize=13)
ax.legend(fontsize=11)
ax.grid(True, alpha=0.3)
plt.tight_layout()
save_path_5 = os.path.join(PLOTS_DIR, "ae_learning_curve.png")
fig5.savefig(save_path_5, dpi=200, bbox_inches='tight')
print(f"  ✅ Графік 5 збережено: {save_path_5}")
plt.close(fig5)

# ============================================================
# 8. Підсумковий висновок
# ============================================================
print("\n" + "=" * 80)
print("ПІДСУМКОВІ РЕЗУЛЬТАТИ")
print("=" * 80)

# Визначення кращого методу за F1-Score
best_method = "Isolation Forest" if iso_metrics["F1-Score"] >= ae_metrics["F1-Score"] else "Autoencoder"
best_f1 = max(iso_metrics["F1-Score"], ae_metrics["F1-Score"])

print(f"\n🏆 Кращий метод за F1-Score: {best_method} (F1 = {best_f1:.4f})")
print(f"\n📊 Порівняльна таблиця:")
print("-" * 80)
print(f"{'Метрика':<20} {'Isolation Forest':<20} {'Autoencoder':<20}")
print("-" * 80)
for metric in ['Precision', 'Recall', 'F1-Score', 'Accuracy', 'AUC-ROC']:
    print(f"{metric:<20} {iso_metrics[metric]:<20.4f} {ae_metrics[metric]:<20.4f}")
print("-" * 80)
print(f"{'Виявлено аномалій':<20} {iso_metrics['Detected Anomalies']:<20} {ae_metrics['Detected Anomalies']:<20}")
print(f"{'Час (с)':<20} {iso_time:<20.2f} {ae_time:<20.2f}")

# Збереження підсумку
summary_text = f"""
ПОРІВНЯННЯ МЕТОДІВ ВИЯВЛЕННЯ АНОМАЛІЙ
Датасет: NAB Machine Temperature System Failure
Дата: {pd.Timestamp.now().strftime('%Y-%m-%d')}

Кращий метод: {best_method} (F1-Score = {best_f1:.4f})

Isolation Forest:
  - Precision: {iso_metrics['Precision']:.4f}
  - Recall: {iso_metrics['Recall']:.4f}
  - F1-Score: {iso_metrics['F1-Score']:.4f}
  - AUC-ROC: {iso_metrics['AUC-ROC']:.4f}
  - Виявлено аномалій: {iso_metrics['Detected Anomalies']}
  - Час: {iso_time:.2f} с

Autoencoder:
  - Precision: {ae_metrics['Precision']:.4f}
  - Recall: {ae_metrics['Recall']:.4f}
  - F1-Score: {ae_metrics['F1-Score']:.4f}
  - AUC-ROC: {ae_metrics['AUC-ROC']:.4f}
  - Виявлено аномалій: {ae_metrics['Detected Anomalies']}
  - Час: {ae_time:.2f} с

Ground-truth: {len(gt_timestamps)} подій, {n_gt_anomalies} точок-аномалій
"""

with open(os.path.join(PLOTS_DIR, "if_ae_comparison_summary.txt"), 'w', encoding='utf-8') as f:
    f.write(summary_text)

print(f"\n✅ Підсумок збережено: {PLOTS_DIR}/if_ae_comparison_summary.txt")
print("\n" + "=" * 80)
print("ГОТОВО!")
print("=" * 80)
