"""
Конвертер даних з TXT у CSV формат
Розпарсює дані з датчиків (метео, газ, температура реле) і зберігає у CSV
"""

import re
import csv
from datetime import datetime
from pathlib import Path


class TextToCSVConverter:
    """Конвертує текстовий лог датчиків у CSV"""
    
    def __init__(self, input_file, output_file=None):
        """
        Args:
            input_file: Шлях до вхідного TXT файлу
            output_file: Шлях до вихідного CSV файлу (якщо None, буде автоматично згенерований)
        """
        self.input_file = input_file
        
        if output_file is None:
            # Автоматичне ім'я виходу: замінити .txt на .csv
            self.output_file = str(Path(input_file).with_suffix('.csv'))
        else:
            self.output_file = output_file
        
        self.data = []
    
    def parse_file(self):
        """Розпарсує TXT файл і витягує дані датчиків"""
        current_record = {}
        last_timestamp = None
        
        try:
            with open(self.input_file, 'r', encoding='utf-8') as f:
                lines = f.readlines()
            
            for line in lines:
                line = line.strip()
                
                if not line:
                    continue
                
                # Розбити на дві частини: час та дані (розділено комою)
                # Формат: "10.05.2023 9:17:46",__________________ 
                match = re.match(r'^"([^"]+)","?([^"]*)"?$', line)
                
                if not match:
                    continue
                
                timestamp = match.group(1).strip()
                data_part = match.group(2).strip()
                
                last_timestamp = timestamp
                
                # Перевірити чи це розділювач запису (новий набір даних)
                if "____" in data_part:
                    # Якщо у нас є попередній запис, додаємо його
                    if current_record and 'DateTime' in current_record:
                        self.data.append(current_record)
                    # Створюємо новий запис з часом
                    current_record = {'DateTime': timestamp}
                    continue
                
                # Парсимо метеоданні
                if "temp:" in data_part:
                    match = re.search(r'temp:\s*([\d.]+)', data_part)
                    if match:
                        current_record['Temperature'] = float(match.group(1))
                
                if "hum:" in data_part:
                    match = re.search(r'hum:\s*([\d.]+)', data_part)
                    if match:
                        current_record['Humidity'] = float(match.group(1))
                
                if "pres:" in data_part:
                    match = re.search(r'pres:\s*([\d.]+)', data_part)
                    if match:
                        current_record['Pressure'] = float(match.group(1))
                
                # Парсимо газові показники
                if "GAZ Mehtan:" in data_part:
                    match = re.search(r'GAZ Mehtan:\s*([\d]+)', data_part)
                    if match:
                        current_record['gas_sensor_reading'] = int(match.group(1))
                
                # Парсимо температуру реле
                if "Temp Rele" in data_part:
                    match = re.search(r'Temp Rele\d+:\s*([\d]+)', data_part)
                    if match:
                        current_record['Relay_Temperature'] = int(match.group(1))
            
            # Додаємо останній запис
            if current_record and 'DateTime' in current_record:
                self.data.append(current_record)
            
            print(f"✓ Розпарсено {len(self.data)} записів з {self.input_file}")
            
        except FileNotFoundError:
            print(f"❌ Помилка: Файл {self.input_file} не знайдений")
            return False
        except Exception as e:
            print(f"❌ Помилка при парсингу: {e}")
            return False
        
        return True
    
    def save_to_csv(self):
        """Зберігає парсені дані у CSV файл"""
        if not self.data:
            print("⚠️  Немає даних для збереження")
            return False
        
        try:
            # Визначити всі можливі стовпці
            fieldnames = [
                'DateTime',
                'Temperature',
                'Humidity',
                'Pressure',
                'gas_sensor_reading',
                'Relay_Temperature',
            ]
            
            with open(self.output_file, 'w', newline='', encoding='utf-8') as csvfile:
                writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
                
                # Написати заголовок
                writer.writeheader()
                
                # Написати дані
                writer.writerows(self.data)
            
            print(f"✓ Дані успішно збережено у {self.output_file}")
            print(f"  📊 Розмір файлу: {len(self.data)} рядків")
            return True
        
        except Exception as e:
            print(f"❌ Помилка при збереженні CSV: {e}")
            return False
    
    def convert(self):
        """Основна функція конвертації"""
        print(f"📥 Конвертування {self.input_file}...")
        print("-" * 50)
        
        if self.parse_file():
            self.save_to_csv()
            print("-" * 50)
            print("✅ Конвертація завершена!")
            return True
        return False
    
    def get_statistics(self):
        """Показує статистику по розпарсеним даним"""
        if not self.data:
            print("Немає даних для статистики")
            return
        
        print("\n📊 Статистика по даних:")
        print("-" * 50)
        
        temps = [r.get('Temperature') for r in self.data if 'Temperature' in r]
        humidities = [r.get('Humidity') for r in self.data if 'Humidity' in r]
        pressures = [r.get('Pressure') for r in self.data if 'Pressure' in r]
        gas_values = [
            r.get('gas_sensor_reading')
            for r in self.data
            if 'gas_sensor_reading' in r
        ]
        relay_temps = [r.get('Relay_Temperature') for r in self.data if 'Relay_Temperature' in r]
        
        if temps:
            print(f"🌡️  Температура: min={min(temps):.2f}°C, max={max(temps):.2f}°C, avg={sum(temps)/len(temps):.2f}°C")
        
        if humidities:
            print(f"💧 Вологість: min={min(humidities):.2f}%, max={max(humidities):.2f}%, avg={sum(humidities)/len(humidities):.2f}%")
        
        if pressures:
            print(f"⬇️  Тиск: min={min(pressures):.2f}mm, max={max(pressures):.2f}mm, avg={sum(pressures)/len(pressures):.2f}mm")
        
        if co2_values:
            print(f"💨 Метан (CO2): min={min(co2_values)}ppm, max={max(co2_values)}ppm, avg={sum(co2_values)//len(co2_values)}ppm")
        
        if relay_temps:
            print(f"🔄 Температура реле: min={min(relay_temps)}°C, max={max(relay_temps)}°C, avg={sum(relay_temps)//len(relay_temps)}°C")
        
        print("-" * 50)


def convert_multiple_files(directory, pattern="*.txt"):
    """
    Конвертує всі TXT файли у директорії в CSV
    
    Args:
        directory: Шлях до директорії
        pattern: Шаблон для пошуку файлів (за замовчуванням *.txt)
    """
    dir_path = Path(directory)
    txt_files = list(dir_path.glob(pattern))
    
    if not txt_files:
        print(f"⚠️  TXT файлів не знайдено у {directory}")
        return
    
    print(f"🔍 Знайдено {len(txt_files)} файлів для конвертації\n")
    
    for txt_file in txt_files:
        converter = TextToCSVConverter(str(txt_file))
        converter.convert()
        converter.get_statistics()
        print("\n")


if __name__ == "__main__":
    # Приклад 1: Конвертити один файл
    print("=" * 60)
    print("КОНВЕРТЕР TXT -> CSV")
    print("=" * 60 + "\n")
    
    # Импорт для роботи з файлами
    from pathlib import Path
    import pandas as pd
    import numpy as np
    
    # Папка з вихідними даними
    data_folder = Path("data")
    
    # Перевірити чи папка існує
    if not data_folder.exists():
        print(f"⚠️  Папка {data_folder} не знайдена. Створення папки...")
        data_folder.mkdir(exist_ok=True)
        print(f"✓ Папка створена за адресою: {data_folder.absolute()}")
        print(f"⏳ Помістіть TXT файли у папку {data_folder} та запустіть скрипт знову")
    else:
        # Знайти всі TXT файли у папці
        txt_files = list(data_folder.glob("*.txt"))
        
        if not txt_files:
            print(f"⚠️  TXT файлів не знайдено у папці {data_folder}")
            print(f"📝 Приклад: Розмістіть файли у {data_folder.absolute()}\\")
            print(f"\nОбробка одного файлу замість цього...")
            
            # Конвертити одиничний файл якщо він існує
            if Path("2023-05-10-02.txt").exists():
                converter = TextToCSVConverter("2023-05-10-02.txt")
                if converter.convert():
                    converter.get_statistics()
        else:
            print(f"🔍 Знайдено {len(txt_files)} файлів для обробки\n")
            
            # Список для збереження всіх DataFrames
            all_dataframes = []
            
            # Обробити кожен файл
            for txt_file in sorted(txt_files):
                print(f"\n{'='*60}")
                print(f"📄 Обробка: {txt_file.name}")
                print(f"{'='*60}")
                
                converter = TextToCSVConverter(str(txt_file), output_file=None)
                
                if converter.parse_file():
                    # Конвертувати розпарсені дані в DataFrame
                    if converter.data:
                        df = pd.DataFrame(converter.data)
                        all_dataframes.append(df)
                        print(f"✓ Розпарсено {len(converter.data)} записів")
                        converter.get_statistics()
                    else:
                        print(f"⚠️  Немає даних у файлі")
                else:
                    print(f"❌ Помилка при обробці файлу")
            
            # Об'єднати всі дані в один CSV
            if all_dataframes:
                print(f"\n{'='*60}")
                print(f"📊 ОБ'ЄДНАННЯ ВСІХ ДАНИХ")
                print(f"{'='*60}")
                
                # Об'єднати всі DataFrames
                combined_df = pd.concat(all_dataframes, ignore_index=True)
                
                # Сортування по DateTime (якщо він є)
                if 'DateTime' in combined_df.columns:
                    combined_df['DateTime'] = pd.to_datetime(
                        combined_df['DateTime'], 
                        format='%d.%m.%Y %H:%M:%S',
                        errors='coerce'
                    )
                    combined_df = combined_df.sort_values('DateTime').reset_index(drop=True)
                
                # Видалення повних дублікатів
                initial_rows = len(combined_df)
                combined_df = combined_df.drop_duplicates().reset_index(drop=True)
                removed_duplicates = initial_rows - len(combined_df)
                
                if removed_duplicates > 0:
                    print(f"🔄 Видалено дублікатів: {removed_duplicates}")
                
                # Збереження в один CSV файл
                output_file = "data.csv"
                combined_df.to_csv(output_file, index=False, encoding='utf-8')
                
                print(f"\n✓ Дані об'єднані успішно!")
                print(f"✓ Файл збережено: {output_file}")
                print(f"✓ Всього записів: {len(combined_df)}")
                print(f"✓ Період: {combined_df['DateTime'].min()} до {combined_df['DateTime'].max()}")
                
                # Статистика
                print(f"\n📊 ЗАГАЛЬНА СТАТИСТИКА ПО ВСІХ ДАНИХ:")
                print(f"{'='*60}")
                
                numeric_cols = combined_df.select_dtypes(include=[np.number]).columns
                
                for col in numeric_cols:
                    valid_data = combined_df[col].dropna()
                    if len(valid_data) > 0:
                        print(f"\n{col}:")
                        print(f"  📊 Записів: {len(valid_data)} (пропусків: {len(combined_df) - len(valid_data)})")
                        print(f"  📈 Min: {valid_data.min():.2f}")
                        print(f"  📉 Max: {valid_data.max():.2f}")
                        print(f"  📊 Середнє: {valid_data.mean():.2f}")
                        print(f"  📐 Медіана: {valid_data.median():.2f}")
                
                print(f"{'='*60}")
                print(f"\n✅ КОНВЕРТАЦІЯ ЗАВЕРШЕНА!")
                print(f"\n💾 Файл {output_file} готовий для аналізу!")
                
            else:
                print(f"\n❌ Помилка: Не вдалося обробити жодного файлу")
