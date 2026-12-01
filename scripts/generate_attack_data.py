import pandas as pd
import numpy as np
import os

# Перехід в кореневу директорію проекту
os.chdir('..')

np.random.seed(42)

# 1. Завантаження реальних даних
df = pd.read_csv('data.csv', parse_dates=['DateTime'])
df = df.sort_values('DateTime').reset_index(drop=True)

print(f"Завантажено {len(df)} записів")
print(f"Діапазон дат: {df['DateTime'].min()} - {df['DateTime'].max()}")
print(f"Температура: мін={df['Temperature'].min():.2f}, макс={df['Temperature'].max():.2f}")

# 2. Визначення періоду атаки (40%-60% даних)
T = len(df)
attack_start = int(0.4 * T)
attack_end = int(0.6 * T)
print(f"\nПеріод атаки: рядки {attack_start} - {attack_end-1}")

# 3. Створення змішаних даних з атаками
df_attack = df.copy()

# FDI-атака: додаємо +15°C до Temperature у період атаки
df_attack.loc[attack_start:attack_end-1, 'Temperature'] += 15.0

# Додаємо шум для реалістичності
df_attack.loc[attack_start:attack_end-1, 'Temperature'] += np.random.normal(0, 0.5, attack_end - attack_start)

# 4. Збереження змішаного файлу
df_attack.to_csv('data_with_attacks.csv', index=False)
print(f"\n✅ Змішаний файл збережено: data_with_attacks.csv")
print(f"   - Всього рядків: {len(df_attack)}")
print(f"   - Температура (оригінал): мін={df['Temperature'].min():.2f}, макс={df['Temperature'].max():.2f}")
print(f"   - Температура (з атакою): мін={df_attack['Temperature'].min():.2f}, макс={df_attack['Temperature'].max():.2f}")

# 5. Створення файлу для порівняння (чисті дані)
df_clean = df.copy()
df_clean.to_csv('data_clean.csv', index=False)
print(f"\n✅ Чистий файл збережено: data_clean.csv")
