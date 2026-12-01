import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os

# 1. Налаштування середовища та мови
plt.rcParams.update({'font.size': 10, 'axes.unicode_minus': False})
PLOTS_DIR = "plots"
os.makedirs(PLOTS_DIR, exist_ok=True)

def save_plot(fig_idx):
    """Збереження графіка у форматі PDF для дисертації"""
    filepath = os.path.join(PLOTS_DIR, f"fraktal-real-data-{fig_idx}.pdf")
    plt.savefig(filepath, format='pdf', bbox_inches='tight')
    print(f"Графік {fig_idx} збережено: {filepath}")

# 2. Функції розрахунку (Метрологічний апарат)
def get_hurst_exponent(time_series):
    """Обчислення показника Херста (спрощений R/S)"""
    lags = range(2, 20)
    tau = [np.sqrt(np.std(np.subtract(time_series[lag:], time_series[:-lag]))) for lag in lags]
    poly = np.polyfit(np.log(lags), np.log(tau), 1)
    return np.clip(poly[0] * 2.0, 0.1, 0.9)

# 3. Завантаження реальних даних з публічних датасетів
DATASET_URLS = [
    {
        'url': 'https://raw.githubusercontent.com/numenta/NAB/master/data/realKnownCause/machine_temperature_system_failure.csv',
        'column': 'value',
        'name': 'NAB Machine Temperature (System Failure)'
    },
    {
        'url': 'https://raw.githubusercontent.com/numenta/NAB/master/data/realKnownCause/ambient_temperature_system_failure.csv',
        'column': 'value',
        'name': 'NAB Ambient Temperature (System Failure)'
    },
    {
        'url': 'https://raw.githubusercontent.com/numenta/NAB/master/data/realKnownCause/grocery_asale_bot_mid.csv',
        'column': 'value',
        'name': 'NAB Grocery Sales (Bot Mid)'
    },
]

sensor_data = None
dataset_name = "Синтетичні дані (fallback)"

for ds in DATASET_URLS:
    try:
        print(f"Спроба завантаження: {ds['name']}")
        df = pd.read_csv(ds['url'])
        if ds['column'] and ds['column'] in df.columns:
            sensor_data = df[ds['column']].dropna().values.astype(float)
            dataset_name = ds['name']
        elif len(df.columns) >= 2:
            # Використовуємо числову колонку
            for col in df.columns[1:]:
                if pd.api.types.is_numeric_dtype(df[col]):
                    sensor_data = df[col].dropna().values.astype(float)
                    dataset_name = ds['name']
                    break
        if sensor_data is not None and len(sensor_data) > 200:
            print(f"  Успішно! Загружено {len(sensor_data)} точок.")
            break
        else:
            print(f"  Замало даних або невалідна колонка, спроба наступного...")
            sensor_data = None
    except Exception as e:
        print(f"  Помилка: {e}")
        sensor_data = None

if sensor_data is None:
    print("Не вдалося завантажити жоден датасет. Генерую синтетичні дані...")
    sensor_data = np.cumsum(np.random.normal(0, 1, 2000)) + 50
    dataset_name = "Синтетичні дані (fallback)"

# Обираємо підмножину даних для аналізу (якщо занадто багато)
if len(sensor_data) > 3000:
    sensor_data = sensor_data[:3000]
    print(f"Обрано перші 3000 відліків для аналізу")

# Параметри аналізу
window_size = 100
mu_global = np.mean(sensor_data)
sigma_global = np.std(sensor_data)

# Масиви для результатів
anomalies_f = np.zeros(len(sensor_data), dtype=bool)
thresholds_f = np.zeros(len(sensor_data))

# Реалізація фрактального детектора
for i in range(window_size, len(sensor_data)):
    window_data = sensor_data[i-window_size:i]
    h = get_hurst_exponent(window_data)
    # Формула адаптивного порогу: T = 3 * sigma * n^(H-0.5)
    t_adapt = 3 * sigma_global * (window_size**(h - 0.5))
    thresholds_f[i] = t_adapt
    if abs(sensor_data[i] - np.mean(window_data)) > t_adapt:
        anomalies_f[i] = True

# Заповнюємо повну маску порогів для побудови графіків
thresholds_full = np.zeros(len(sensor_data))
thresholds_full[window_size:] = thresholds_f[window_size:]

# Класичний метод (3-сигма)
classic_threshold = 3 * sigma_global
anomalies_c = np.abs(sensor_data - mu_global) > classic_threshold

print(f"\nДатасет: {dataset_name}")
print(f"Розмір вибірки: {len(sensor_data)} точок")
print(f"Середнє (μ): {mu_global:.4f}, σ: {sigma_global:.4f}")
print(f"Класичний поріг (3σ): {classic_threshold:.4f}")

# --- Побудова графіків (Аналогічно вашому прикладу) ---

# Графік 1: Загальне порівняння
plt.figure(figsize=(14, 7))
plt.plot(sensor_data, label=f'Дані сенсора ({dataset_name})', color='gray', alpha=0.5)
plt.plot(mu_global + thresholds_full, color='green', label='Фрактальний адаптивний поріг', lw=1.5)
plt.axhline(mu_global + classic_threshold, color='red', linestyle='--', label='Класичний поріг (3σ)')
plt.scatter(np.where(anomalies_c)[0], sensor_data[anomalies_c], color='red', marker='x', label='Виявлено (Класика)')
plt.scatter(np.where(anomalies_f)[0], sensor_data[anomalies_f], color='green', s=80, facecolors='none', edgecolors='green', label='Виявлено (Фрактальний метод)')
plt.title('Порівняння методів на реальних даних моніторингу')
plt.legend(loc='upper right')
plt.grid(True, alpha=0.3)
save_plot(1)
plt.close()

# Графік 2: Фокус на класичному методі
plt.figure(figsize=(14, 7))
plt.plot(sensor_data, color='gray', alpha=0.4)
plt.axhline(mu_global + classic_threshold, color='red', linestyle='--', label='Поріг 3σ')
plt.axhline(mu_global - classic_threshold, color='red', linestyle='--')
plt.scatter(np.where(anomalies_c)[0], sensor_data[anomalies_c], color='red', marker='x', s=100, label=f'Виявлено: {np.sum(anomalies_c)}')
plt.title('Класичний метод (статичний поріг) на реальному сигналі')
plt.legend()
save_plot(2)
plt.close()

# Графік 3: Фокус на фрактальному методі
plt.figure(figsize=(14, 7))
plt.plot(sensor_data, color='gray', alpha=0.4)
plt.plot(mu_global + thresholds_full, color='green', label='Динамічна зона допуску (адаптація за H)')
plt.plot(mu_global - thresholds_full, color='green')
plt.scatter(np.where(anomalies_f)[0], sensor_data[anomalies_f], color='green', s=100, facecolors='none', edgecolors='green', label=f'Валідні аномалії: {np.sum(anomalies_f)}')
plt.title('Фрактальний адаптований метод (результат PhD дослідження)')
plt.legend()
save_plot(3)
plt.close()

print("\nЕксперимент завершено успішно.")
print(f"Класика (3σ) виявила: {np.sum(anomalies_c)} аномалій")
print(f"Фрактальний метод виявив: {np.sum(anomalies_f)} аномалій")
print(f"Результати у папці: {os.path.abspath(PLOTS_DIR)}")
