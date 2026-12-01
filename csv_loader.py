"""
Скрипт для роботи з CSV даними датчиків у admin.py
Замініть код читання даних у admin.py на цей скрипт
"""

import pandas as pd
import numpy as np
import os

# Функція для завантаження CSV даних
def load_sensor_data(csv_file="2023-05-10-02.csv"):
    """
    Завантажує дані з CSV файлу
    
    Args:
        csv_file: Шлях до CSV файлу
    
    Returns:
        DataFrame з даними датчиків
    """
    if not os.path.exists(csv_file):
        raise FileNotFoundError(f"❌ Файл {csv_file} не знайдений")
    
    print(f"📂 Завантаження даних з {csv_file}...")
    
    # Читання CSV файлу
    df = pd.read_csv(csv_file)
    
    # Перетворення DateTime у формат datetime
    df['DateTime'] = pd.to_datetime(df['DateTime'], format='%d.%m.%Y %H:%M:%S')
    
    # Встановлення DateTime як індекс
    df.set_index('DateTime', inplace=True)
    
    print(f"✓ Завантажено {len(df)} записів датчиків")
    print(f"✓ Стовпці: {', '.join(df.columns.tolist())}")
    print(f"✓ Період: {df.index.min()} до {df.index.max()}")
    
    return df


def prepare_data_for_analysis(df):
    """
    Підготовка даних для аналізу аномалій
    
    Args:
        df: DataFrame з даними
    
    Returns:
        Очищені дані для ML аналізу
    """
    print("\n📊 Підготовка даних для аналізу...")
    
    # Видалення рядків з відсутніми значеннями
    df_clean = df.dropna()
    print(f"✓ Видалено рядків з відсутніми значеннями: {len(df) - len(df_clean)}")
    
    # Заповнення пропусків вперед та назад (для часових рядів)
    df_clean = df_clean.ffill().bfill()
    
    # Вилучення числових стовпців для аналізу
    numeric_cols = df_clean.select_dtypes(include=[np.number]).columns
    
    return df_clean, numeric_cols


def display_statistics(df):
    """
    Виводить статистику по даним
    
    Args:
        df: DataFrame з даними
    """
    print("\n📈 Статистика по даним:")
    print("=" * 60)
    print(df.describe().to_string())
    print("=" * 60)


# Для прямої інтеграції у admin.py, замініть це:
# ============================================================
# module_A_df = pd.read_csv("datasets/module_A_data.csv")
# module_B_df = pd.read_csv("datasets/module_B_data.csv")
# module_C_df = pd.read_csv("datasets/module_C_data.csv")
# df = pd.concat([module_A_df, module_B_df, module_C_df], ignore_index=True)
# ============================================================

# На це:
# ============================================================
# df = load_sensor_data("2023-05-10-02.csv")
# df, numeric_cols = prepare_data_for_analysis(df)
# ============================================================

if __name__ == "__main__":
    # Приклад використання
    print("=" * 60)
    print("УТИЛІТА РОБОТИ З CSV ДАНИМИ ДАТЧИКІВ")
    print("=" * 60)
    
    try:
        # Завантаження даних
        df = load_sensor_data("2023-05-10-02.csv")
        
        # Підготовка даних
        df_clean, numeric_cols = prepare_data_for_analysis(df)
        
        # Виведення статистики
        display_statistics(df_clean)
        
        print("\n✅ Дані готові до аналізу!")
        print(f"\nДля використання у admin.py додайте цей импорт:")
        print("from csv_loader import load_sensor_data, prepare_data_for_analysis")
        
    except Exception as e:
        print(f"❌ Помилка: {e}")
