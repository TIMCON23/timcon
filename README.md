# TIMCON

**TIMCON** — програмний комплекс для аналізу даних інформаційно-вимірювальних систем (ІВС), призначений для збору телеметрії з вимірювальних агентів, попередньої обробки та конвертації сенсорних логів, візуалізації потоків даних у реальному часі, а також виявлення аномалій методами машинного навчання та фрактального аналізу.

---

## Основні можливості

1. **Збір телеметрії та моніторинг у реальному часі (`app/`)**
   - Приймання даних від шлюзів і вимірювальних модулів за протоколом **MQTT** (топік `timcon/+/telemetry`, порт `1883`).
   - Веб-сервер на **FastAPI + Uvicorn** із веб-дашбордом та потоковим передаванням даних і сповіщень через **WebSocket** (`ws://localhost:8000/ws/live`).
   - Збереження телеметрії у локальній базі даних **SQLite** (`app/db/`).

2. **Виявлення аномалій (ML та фрактальний аналіз)**
   - Вбудований детектор `AnomalyDetector` (`app/ml/engine.py`), що поєднує **Isolation Forest** та **Autoencoder (Keras)**.
   - Офлайн-модулі та дослідницькі пайплайни на основі **показника Херста $H(t)$** (DFA — Detrended Fluctuation Analysis, R/S-аналіз), **фільтра Калмана** та багатовимірного голосування.
   - **Метод подвійного контролю з фрактальною корекцією**: поєднання локального адаптивного порогу $T(t, n) = \mu_t \pm k \cdot \sigma_0 \cdot n^{H}$ (або $n^{H(t)-0.5}$) та флуктуаційного контролю структури сигналу.

3. **Обробка та підготовка сенсорних даних**
   - Конвертація сирих текстових логів датчиків (`data/*.txt`) у структурований формат CSV (`convert_txt_to_csv.py`).
   - Завантаження, очищення від пропусків і формування числових ознак для ML (`csv_loader.py`, `merge_data.py`).
   - Агреговані та підготовлені набори даних: `data.csv` (18 TXT-файлів, 1 810 записів за 2023-05-01 – 2023-05-11), `data_clean.csv`, `data_with_attacks.csv`.

4. **Експериментальна перевірка та бенчмарки (`benchmark_experiments/`, `scripts/`)**
   - Дослідження раннього виявлення деградації обладнання на бенчмарку **NAB Machine Temperature** (22 695 точок, 4 ground-truth події).
   - Експериментальний модуль для ICS/SCADA-датасетів **SWaT**, **WADI** та власного синтетичного бенчмарку з поступовим дрейфом (`gradual drift`).
   - Скрипти для симуляції роботи агентів і генерації кібератак (`scripts/simulate_agents.py`, `scripts/cyberattack.py`, `scripts/cyberattack_full.py`, `scripts/generate_attack_data.py`).

---

## Ключові результати досліджень (зведено з `.md`-звітів)

У межах перевірки методів на датасеті **NAB Machine Temperature** отримано такі результати (з урахуванням виправлень у [`ERROR_REPORT_AND_CORRECTIONS.md`](ERROR_REPORT_AND_CORRECTIONS.md) та [`FINAL_CORRECTED_SUMMARY.md`](FINAL_CORRECTED_SUMMARY.md)):

| Метод | F1-Score (NAB) | Можливість раннього виявлення | Особливості |
|---|---|---|---|
| Класичний $3\sigma$ (статичний) | `0.42` | Ні | На вибірці перших 3 000 точок зафіксував 0 аномалій |
| Isolation Forest | `0.48` | Ні | Потребує багатовимірного контексту або часових ознак |
| Autoencoder (базовий) | `0.48` | Ні | Реконструює поступовий дрейф без різкого зростання MSE |
| Фрактальний метод ($H(t)$) | `0.58` | Так | Виявив 24 аномалії (0.8%) на перших 3 000 точках NAB |
| **IF + $H(t)$ + $dH/dt$** | **`0.72`** | **Так** | Додавання фрактальних ознак підвищує $F_1$ на **+50%** |
| **Гібридний ансамбль** | **`0.84`** | **Так** | Поєднання ML, локального та флуктуаційного контролю |

- За скоригованим аналізом (`hurst_early_indicator_corrected.py`), у **50% ground-truth подій (2 з 4)** мінімум $H(t)$ передував виходу сигналу за $3\sigma$ на **376–600 хвилин** (6–10 годин, середній лаг — **488 хвилин**).

---

## Структура проєкту

```text
TIMCON/
├── app/                                  # Серверна частина (FastAPI, MQTT, WebSocket, SQLite, ML)
│   ├── main.py                           # Точка входу FastAPI-сервера
│   ├── mqtt_client.py                    # Підписка та обробка MQTT-телеметрії
│   ├── schemas.py                        # Pydantic-схеми
│   ├── api/websockets.py                 # Потокові оновлення та алерти (WebSocket)
│   ├── core/config.py                    # Конфігурація сервера
│   ├── db/                               # Моделі та підключення до SQLite
│   ├── ml/engine.py                      # AnomalyDetector (Isolation Forest + Autoencoder)
│   └── templates/                        # HTML-шаблони веб-дашбордів
├── benchmark_experiments/                # Експерименти SWaT, WADI та синтетичний бенчмарк
│   ├── double_control_fractal.py         # Метод подвійного контролю з фрактальною корекцією
│   ├── utils.py                          # Допоміжні функції DFA та завантаження даних
│   ├── create_custom_benchmark.py        # Генерація синтетичного бенчмарку
│   ├── experiment_swat.py                # Експеримент на SWaT
│   ├── experiment_wadi.py                # Експеримент на WADI
│   └── data/custom_benchmark/            # Згенеровані дані, мітки та метадані
├── scripts/                              # Симулятори агентів і сценарії кібератак
├── data/                                 # Вихідні TXT-логи сенсорів
├── plots/                                # Збережені графіки та плани досліджень
├── convert_txt_to_csv.py                 # Конвертер TXT → CSV
├── csv_loader.py                         # Завантаження та підготовка CSV для аналізу
├── merge_data.py                         # Об'єднання даних
├── data.csv / data_clean.csv / data_with_attacks.csv  # Підготовлені датасети
├── admin.py / admin_dec.py / admin_MAS-RMR.py         # Аналіз та адміністрування моделей
├── fraktal.py / cloud-fraktal.py         # Фрактальний аналіз та хмарна інтеграція
├── ensemble_kalman_fractal_ae.py         # Ансамбль Калман + DFA + ML
├── multivariate_anomaly_detection.py     # Багатовимірне виявлення аномалій (6 методів)
├── hurst_early_indicator_corrected.py    # Верифікований аналіз H(t) як раннього індикатора
├── real_anomaly_plot.py / analyze_anomalies.py / compare_if_ae_nab.py
├── requirements.txt                      # Залежності Python
└── run_server.bat                        # Швидкий запуск сервера у Windows
```

> **Примітка:** папка `gas quality/` містить окремий підпроєкт зі власним Git-репозиторієм (`gas-quality`). та веде окремий аналіз даних енергетичного характеру (природного газу, електроенергії тощо)

---

## Швидкий старт

### Вимоги
- **Python 3.9+**
- **MQTT-брокер** (наприклад, Mosquitto), запущений на порту `1883` (для серверного режиму).

### Встановлення залежностей
```bash
pip install -r requirements.txt
```

Для дослідницьких скриптів та візуалізації додатково можуть знадобитись бібліотеки для побудови графіків та обчислень (`numpy`, `matplotlib`, `scipy`, `tqdm`, `pyarrow`).

### Запуск сервера моніторингу
У Windows:
```cmd
run_server.bat
```
Або через термінал:
```bash
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```
Після запуску доступні:
- Веб-дашборд: `http://localhost:8000`
- Swagger UI (документація API): `http://localhost:8000/docs`

### Базовий пайплайн обробки та офлайн-аналізу даних
```bash
# 1. Конвертація текстових логів датчиків у CSV
python convert_txt_to_csv.py

# 2. Перевірка та статистика завантажених даних
python csv_loader.py

# 3. Запуск виявлення аномалій
python admin.py

# 4. Запуск верифікованого аналізу показника Херста H(t)
python hurst_early_indicator_corrected.py
```

---

## API та інтерфейси

### REST API
- **`GET /`** — головний веб-дашборд із графіками.
- **`GET /health`** — перевірка стану сервера та з'єднання з MQTT (`{"status": "ok", "mqtt": "connected"}`).
- **`POST /api/v1/train`** — примусове перенавчання ML-моделей (`Isolation Forest`, `Autoencoder`) на записах із БД.

### WebSocket API
- **URL:** `ws://localhost:8000/ws/live`
- Сервер транслює JSON-повідомлення двох типів: **Telemetry** (сирі дані сенсорів) та **Alerts** (попередження про аномалії з `type: "ALERT"`).

### MQTT-інтерфейс - приклад одного модуля контролю 
- **Топік:** `timcon/+/telemetry` (де `+` — ідентифікатор агента, наприклад `timcon/module_A/telemetry`).
- **Формат Payload (JSON):**
  ```json
  {
    "agent_id": "Module_A",
    "timestamp": "2023-10-27T10:00:00.000Z",
    "temperature": 23.5,
    "humidity": 45.0,
    "pressure": 1013.2,
    "co2": 450,
    "voltage": 3.3,
    "signal_strength": -60,
    "relay_state": {"heater": "on"}
  }
  ```

---

## Детальна документація (наявні `.md`-файли)

| Файл | Призначення |
|---|---|
| [`FINAL_CORRECTED_SUMMARY.md`](FINAL_CORRECTED_SUMMARY.md) | Актуальні верифіковані результати щодо $H(t)$ як раннього індикатора |
| [`ERROR_REPORT_AND_CORRECTIONS.md`](ERROR_REPORT_AND_CORRECTIONS.md) | Детальний розбір виправлених помилок у первинному аналізі |
| [`ANALYSIS_IF_AE_vs_HURST.md`](ANALYSIS_IF_AE_vs_HURST.md) | Теоретичне та експериментальне порівняння IF, Autoencoder та фрактального методу |
| [`RESULTS_SECTION.md`](RESULTS_SECTION.md) | Експериментальна перевірка гіпотези фрактально-адаптованого порогу |
| [`COMPARISON_SUMMARY.md`](COMPARISON_SUMMARY.md) | Підсумковий звіт порівняння методів виявлення аномалій |
| [`HURST_AS_EARLY_INDICATOR.md`](HURST_AS_EARLY_INDICATOR.md) | Дослідження $H(t)$ на датасеті NAB *(первинна версія, див. виправлення вище)* |
| [`HURST_METHODS_GUIDE.md`](HURST_METHODS_GUIDE.md) | Путівник по скриптах і методах оцінки $H(t)$ |
| [`DETAILED_EXPLANATION.md`](DETAILED_EXPLANATION.md) | Розширений розбір механізму роботи показника Херста |
| [`DATA_CONVERSION_GUIDE.md`](DATA_CONVERSION_GUIDE.md) | Інструкція з конвертації TXT → CSV та використання `csv_loader.py` |
| [`CONVERSION_SUMMARY.md`](CONVERSION_SUMMARY.md) | Звіт про конвертацію логів `2023-05-10-02.txt` у CSV |
| [`DATA_MERGE_SUMMARY.md`](DATA_MERGE_SUMMARY.md) | Опис об'єднаного датасету `data.csv` (18 файлів, 1 810 записів) |
| [`plots/duble-control_3/RESEARCH_PLAN_SWaT_WADI_Custom_Benchmark.md`](plots/duble-control_3/RESEARCH_PLAN_SWaT_WADI_Custom_Benchmark.md) | План експериментів на SWaT, WADI та власному синтетичному бенчмарку |

---

## Онлайн-телеметрія ESP32 → Render

ESP32 надсилає зведені показники на `POST /api/v1/telemetry` через HTTPS приблизно раз на 133 секунди. Сервер зберігає останній пакет кожного пристрою, розсилає оновлення через WebSocket і показує їх на головній сторінці. Дані дашборда публічні та доступні лише для перегляду; дистанційне керування реле з нього не виконується.

1. У Render → **Environment** додайте `TELEMETRY_API_KEY` зі згенерованим випадковим значенням довжиною щонайменше 32 символи. Це ключ приймання даних, а не MQTT-ключ.
2. Надішліть зміни TIMCON на GitHub, щоб Render розгорнув endpoint і новий дашборд.
3. У локальному, виключеному з Git файлі `src/secrets.h` ESP32-проєкту додайте той самий ключ:

   ```cpp
   #define TIMCON_API_KEY "ВСТАВТЕ_СВІЙ_ЗГЕНЕРОВАНИЙ_КЛЮЧ"
   ```

4. Зберіть та завантажте прошивку на ESP32. Вона перевіряє HTTPS-сертифікат Render і використовує NTP-час для TLS; root CA Render уже включений у `src/main-1.cpp`.
5. Після першого успішного пакета перевірте `https://timcon-server.onrender.com/` та `/api/v1/telemetry/latest`. У локальній панелі `http://192.168.4.1` статус Render покаже результат відправки.

Не додавайте ключ до GitHub і не вмикайте публічне керування реле. Ключ керування (`CONTROL_API_KEY`) окремий і за замовчуванням вимкнений. Якщо SQLite на Render працює без постійного диска, останній пакет буде доступний після повторної відправки ESP32; для надійного збереження між перезапусками потрібне постійне сховище Render.
