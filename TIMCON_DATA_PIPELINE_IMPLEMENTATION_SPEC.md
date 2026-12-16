# TIMCON: технічне завдання на універсальний конвеєр даних і відтворювані експерименти

**Документ:** `TIMCON_DATA_PIPELINE_IMPLEMENTATION_SPEC.md`  
**Версія:** 1.0  
**Дата:** 16.12.2026  
**Цільовий репозиторій:** [TIMCON23/timcon](https://github.com/TIMCON23/timcon)  
**Призначення:** специфікація змін і нових файлів, необхідних для практичного використання TIMCON у дисертаційних експериментах зі статистичним, фрактальним, фізично-інформованим і неконтрольованим ML-аналізом багатопараметричних вимірювальних даних.

---

## 0. Рішення та межі реалізації

Цей документ є **технічним завданням на доопрацювання програмного комплексу** Завдання — зробити TIMCON відтворюваним експериментальним середовищем, яке здатне приймати власні дані та зовнішні набори, перевіряти їхню структуру, формувати узгоджене представлення вимірювальних каналів, запускати однакові експериментальні процедури та зберігати повний протокол результатів.

### 0.1. Цільові набори даних

| Джерело | Що містить | Роль у дослідженні | Важливе обмеження |
|---|---|---|---|
| **3W Dataset 2.0.0 (Petrobras)** | 27 технологічних змінних, часові ряди нафтових свердловин, мітки класу події та стану свердловини; 1 Гц; реальні, симульовані й експертно намальовані екземпляри | Основний нафтогазовий benchmark | Не всі екземпляри є повністю реальними; джерело кожного екземпляра треба зберігати. Мітки не можна подавати в ознаки unsupervised-моделі. |
| **PRONTO** | Процесні дані промислового багатофазного стенда, тривоги/події, журнали операцій, високочастотні ультразвукові та тискові записи, відео | Перевірка на неоднорідних промислових процесних даних і багаточастотних потоках | Експериментальний процес у наборі — повітряно-водяний багатофазний потік; це не набір даних газового промислового вузла чи свердловини. |
| **UCI 322 — Gas Sensor Array under Dynamic Gas Mixtures** | 4 178 504 спостереження, 16 газових сенсорів, 100 Гц; суміші етилену з метаном або CO | Масштабні багатоканальні часові ряди, динамічна реакція сенсорів, стійкість до відмов/дрейфу | Концентрації газів — задані/референсні параметри експерименту; це не мітки відмов сенсорів. На сторінці UCI вказано дослідницьке використання, комерційне використання виключене. |
| **UCI 487 — Gas Sensor Array Temperature Modulation** | 4 095 000 спостережень, 14 MOX-сенсорів, 3,5 Гц; CO, вологість, температура, витрата газової суміші, напруга нагрівача | Багатопараметричний сенсорний аналіз із контекстом температури/вологості/витрати | CO та кліматичні параметри мають власну частоту оновлення; не можна вважати всі колонки синхронними на 3,5 Гц без перевірки часових міток. |
| **UCI 270 — Gas Sensor Array Drift at Different Concentrations** | 13 910 вимірювань; 16 сенсорів; 128 агрегованих ознак; дані розбиті на 10 часових пакетів, що охоплюють 36 місяців | Дослідження міжпакетного/часового дрейфу та перенесення моделей | Це **не сирий безперервний часовий ряд** і не джерело для прямого DFA/Hurst на первинних сигналах. Використовувати для batch/domain-drift експериментів. Комерційне використання виключене. |
| **TIMCON (власні логи й телеметрія)** | Власні температурні, вологісні, барометричні, газосенсорні та інші канали; сирі TXT/CSV і поточна телеметрія модулів | Основна власна платформа для інтеграції, збору, онлайн/офлайн оброблення | Семантику газового каналу, одиниці, частоту, пропуски та реальний час вимірювання треба підтвердити за схемою сенсора й журналами. |

### 0.2. Принципи, які не можна порушувати

1. **Не змішувати різні фізичні джерела в один безконтекстний масив.** Кожен набір імпортується окремо, має власний маніфест, опис каналів і протокол експерименту.
2. **Не підміняти вимірювання реконструкцією.** Інтерпольовані, агреговані та синтетично змінені значення повинні мати окремі позначки походження.
3. **Не використовувати мітки під час навчання unsupervised-моделі.** `class`, `state`, `event`, концентрації-референси й мітки ін'єкцій зберігаються окремо та використовуються після отримання прогнозів для оцінювання.
4. **Не приписувати фізичні закони наборам, у яких немає потрібних величин.** Для 3W/PRONTO можна досліджувати технологічні та балансові обмеження, якщо вони визначені змінними й технологічною схемою; для UCI gas-sensor datasets — переважно сенсорну/міжканальну узгодженість і динаміку відгуку, але не масовий баланс газового потоку.
5. **Не підміняти зовнішні датасети даними TIMCON або навпаки.** Результати для кожного джерела звітуються окремо.
6. **Не формувати показники якості на тестовій вибірці для налаштування моделі.** Масштабування, імпутація, пороги й відбір ознак навчаються/визначаються лише на train-частині.
7. **Зберігати первинні файли без змін.** Усі конвертації створюють нові файли з маніфестом, а не перезаписують джерело.

---

## 1. Аудит поточного TIMCON: що є та що заважає експериментам

Аудит виконано за поточною публічною гілкою `main` репозиторію `TIMCON23/timcon` і доступним кодом/документацією. Перед реалізацією кожну деталь потрібно повторно звірити з актуальним commit SHA.

### 1.1. Наявні можливості, які треба зберегти

- `app/main.py`: FastAPI, REST-інтерфейси телеметрії, історії сенсорів, WebSocket і керування шлюзом.
- `app/mqtt_client.py`: приймання MQTT-повідомлень від агентів.
- `app/db/models.py`: моделі `SensorData`, `DeviceTelemetry`, `SensorReading`, `AnomalyLog`, `GatewayCommand`.
- `app/ml/engine.py`: базові Isolation Forest та Autoencoder.
- `convert_txt_to_csv.py`, `csv_loader.py`, `merge_data.py`: імпорт/конвертація власних логів.
- `multivariate_anomaly_detection.py`: початковий багатовимірний аналіз власних сенсорних даних.
- `benchmark_experiments/`: поточні експерименти з фрактальним контролем, SWaT/WADI і синтетичними сценаріями.

### 1.2. Критичні проблеми, які необхідно виправити

| № | Поточна проблема | Наслідок | Обов'язкова зміна |
|---:|---|---|---|
| 1 | `app/main.py` містить фіксований `SENSOR_HISTORY_FIELDS` | Нові теги 3W, PRONTO, UCI або нові TIMCON-канали не можна коректно реєструвати без змін коду | Винести опис каналів у реєстр/конфігурацію; дозволити динамічні канали в офлайн-пайплайні та контрольовано розширювати онлайн-реєстр |
| 2 | `SensorData` має фіксовані поля `temperature`, `humidity`, `pressure`, `co2` | Не підходить для 27 змінних 3W, 19+ змінних PRONTO або 16/14 каналів UCI | Не використовувати `SensorData` як універсальну модель наукових даних; використовувати канонічний формат Parquet і `SensorReading`/нову схему метаданих для живої телеметрії |
| 3 | `/api/v1/telemetry/history` спирається на allow-list | Нові сенсорні канали недоступні через історичний API | Замінити жорсткий перелік на registry-backed validation або залишити API для live-TIMCON, а зовнішні набори вести через offline pipeline |
| 4 | `train_model_from_db()` читає `SELECT * FROM sensor_data` | Числовий `id` може потрапити до ознак; набір ознак може не збігатися з тим, що подається в `predict()` | Ввести явний `FeatureSchema`, список ознак, виключення ID/часу/міток та збереження схеми разом із моделлю |
| 5 | `predict()` формує DataFrame з довільного словника й передає його в scaler | Можлива невідповідність назв/порядку/кількості колонок навчальним даним | Перед прогнозом формувати вхід за збереженою схемою; перевіряти відсутні/зайві поля й порядок ознак |
| 6 | Поріг Autoencoder задано константою `mse > 1.0` | Поріг не має зв'язку з розподілом похибки нормальних даних | Обчислювати поріг за train-normal/validation-normal; зберігати разом із моделлю та протоколом |
| 7 | DBSCAN присутній у класі, але стандартний DBSCAN не має `predict()` для нових потокових точок | Не можна вважати його готовим online-детектором | DBSCAN використовувати як offline/batch-метод; для online режиму розробити і окремо валідувати механізм віднесення до кластерів або обрати метод із підтримкою novelty detection |
| 8 | `predict()` працює з однією точкою | DFA/Hurst, ковзні статистики й часові ознаки потребують буфера історії | Додати `WindowBuffer`/`WindowFeatureExtractor`, який формує ознаки на часовому вікні |
| 9 | `_store_sensor_history()` використовує серверний `received_at` як час вимірювання | Затримки передавання спотворюють часову шкалу; не можна коректно оцінити дискретизацію | Зберігати окремо `source_timestamp` (час вимірювання), `received_at` (час приймання), `timestamp_quality` |
| 10 | `convert_txt_to_csv.py` записує `GAZ Mehtan` у колонку `CO2_ppm` | Семантична плутанина: метан не можна автоматично називати CO₂ | Необхідно замінити на нейтральний `gas_concentration_raw`/`gas_sensor_reading` з `analyte: unknown` до підтвердження моделі сенсора |
| 11 | `prepare_data_for_analysis()` використовує `ffill().bfill()` і нормалізує весь масив | Можливий витік майбутньої інформації й статистик тестового набору | Навчати імпутер і scaler лише на train; у потоковій обробці не застосовувати backward-fill із майбутніх точок |
| 12 | SWaT/WADI runners можуть генерувати синтетичні дані, якщо зовнішній файл не знайдено | Можна помилково представити синтетичний тест як експеримент на реальному наборі | Синтетичний fallback вимкнути за замовчуванням; дозволяти лише явний прапорець `--allow-synthetic` і завжди маркувати результат `source_kind=synthetic` |
| 13 | `multivariate_anomaly_detection.py` прив'язаний до `data_clean.csv` і п'яти фіксованих колонок | Не масштабується на інші набори | Перенести логіку в загальний runner, який отримує датасет і ознаки з маніфесту |
| 14 | Поточний README згадує `data.csv` приблизно з 1 810 записів за 2023-05-01—2023-05-11, але не описує інтервали/семантику каналів як науковий паспорт | Невідомі пропуски, нерівномірність, джерела та якість каналів | Створити `data/raw/timcon/...` інвентар, `dataset_manifest.json`, профіль пропусків і часових інтервалів |

### 1.3. Спеціальне застереження щодо газового каналу TIMCON

У логах використано текст `GAZ Mehtan`, а в CSV-конвертері він стає `CO2_ppm`. Ця відповідність не є доказом того, що вимірюється саме CO₂, або що датчик селективно вимірює метан. До перевірки маркування модуля, паспорта сенсора, принципу вимірювання та одиниць канал слід зберігати так:

```yaml
canonical_name: gas_sensor_reading
source_name: "GAZ Mehtan"
legacy_column: CO2_ppm
quantity: gas_sensor_response
unit: ppm_reported_by_source
analyte: unknown
analyte_verified: false
sensor_model: unknown
```

Після перевірки документації сенсора цей опис можна уточнити. До того часу заборонено називати показання `methane_ppm` або `co2_ppm` у наукових графіках і висновках.

---

## 2. Цільова архітектура конвеєра даних

### 2.1. Запропонована структура каталогів

Створити такі каталоги й модулі в корені репозиторію:

```text
TIMCON/
├── data_pipeline/                         # Новий пакет: імпорт, нормалізація, валідація
│   ├── __init__.py
│   ├── cli.py                              # Команди inspect/import/validate/prepare
│   ├── contracts.py                        # DatasetBundle, DatasetManifest, ChannelSpec
│   ├── registry.py                         # Реєстр адаптерів
│   ├── provenance.py                       # SHA256, джерело, дата імпорту, ліцензія
│   ├── validation.py                       # Перевірки структури/часу/значень/міток
│   ├── normalization.py                    # Час, одиниці, імена каналів, missing mask
│   ├── splitting.py                        # Часові, групові й міжджерельні split-и
│   ├── adapters/
│   │   ├── __init__.py
│   │   ├── base.py                         # Абстрактний інтерфейс адаптера
│   │   ├── timcon_txt.py                   # Сирі TXT-логи TIMCON
│   │   ├── timcon_csv.py                   # data.csv/data_clean.csv та майбутні CSV
│   │   ├── threew.py                       # Petrobras 3W Parquet
│   │   ├── pronto.py                       # PRONTO процесні/високочастотні файли
│   │   ├── uci322.py                       # UCI 322, два 100-Hz файли
│   │   ├── uci487.py                       # UCI 487, 13 файлів/3.5-Hz
│   │   ├── uci270.py                       # UCI 270, batch/libsvm 128 ознак
│   │   └── generic_csv.py                  # CSV за явним mapping-конфігом
│   ├── features/
│   │   ├── __init__.py
│   │   ├── windowing.py                    # Ковзні вікна, lag/difference/rolling
│   │   ├── temporal.py                     # DFA/Hurst та часові ознаки
│   │   └── cross_channel.py                # Кореляції, залишки, узгодженість каналів
│   └── exporters.py                        # Канонічні Parquet/CSV і звіти
│
├── configs/
│   ├── datasets/
│   │   ├── timcon.yaml
│   │   ├── threew_v2.yaml
│   │   ├── pronto.yaml
│   │   ├── uci322.yaml
│   │   ├── uci487.yaml
│   │   └── uci270.yaml
│   ├── channels/
│   │   └── channel_registry.yaml           # Семантика каналів і одиниці
│   └── experiments/
│       ├── threew_unsupervised.yaml
│       ├── pronto_multirate.yaml
│       ├── uci322_sensor_array.yaml
│       ├── uci487_environmental_context.yaml
│       ├── uci270_batch_drift.yaml
│       └── timcon_multisensor.yaml
│
├── benchmark_experiments/
│   ├── run_experiment.py                   # Новий універсальний запуск
│   ├── algorithms.py                       # Уніфіковані wrapper-и методів
│   ├── metrics.py                          # Точкові/подієві/часові метрики
│   ├── ablation.py                          # Ablation study
│   ├── report.py                            # Автоматичний звіт
│   └── ...                                 # Поточні модулі зберігаються
│
├── data/
│   ├── raw/                                 # Оригінальні зовнішні набори (не комітити)
│   │   ├── timcon/
│   │   ├── threew_v2/
│   │   ├── pronto/
│   │   ├── uci322/
│   │   ├── uci487/
│   │   └── uci270/
│   ├── interim/                             # Канонічні дані до feature engineering
│   └── processed/                           # Підготовлені матриці для запусків
│
├── runs/                                    # Результати кожного experiment_id (не комітити великі файли)
│   └── <experiment_id>/
│       ├── run_manifest.json
│       ├── metrics.json
│       ├── predictions.parquet
│       ├── figures/
│       └── report.md
│
├── tests/
│   ├── test_adapters/
│   ├── test_validation/
│   ├── test_temporal_splits.py
│   ├── test_no_label_leakage.py
│   └── fixtures/                            # Маленькі synthetic fixtures, без повних датасетів
│
└── requirements-research.txt               # Додаткові research-залежності
```

**Не створювати копії повних зовнішніх наборів у Git.** У репозиторії зберігати лише конфігурацію, код, невеликі тестові fixtures та документацію. Повні дані — локально в `data/raw/`, а шлях до них передавати через конфігурацію/CLI. За потреби зберігати SHA256 кожного вхідного файла.

### 2.2. Логіка проходження даних

```mermaid
flowchart TD
    A[Raw dataset files] --> B[Dataset adapter]
    B --> C[Schema and provenance validation]
    C --> D[Canonical dataset bundle]
    D --> E[Train/validation/test split]
    E --> F[Train-only preprocessing]
    F --> G[Feature extraction]
    G --> H[Algorithm runners]
    H --> I[Predictions and anomaly scores]
    I --> J[Evaluation using labels after inference]
    J --> K[Run manifest, metrics, figures, report]
    D --> L[TIMCON online/offline interface]
```

Зовнішні набори повинні проходити основний offline pipeline. Не потрібно передавати мільйони рядків UCI або PRONTO через REST endpoint живої телеметрії. Інтеграція з вебінтерфейсом TIMCON може показувати результати вже завершеного запуску або потокові власні вимірювання.

---

## 3. Канонічний контракт даних

### 3.1. Основний об'єкт `DatasetBundle`

Кожен адаптер має повертати узгоджений пакет:

- `observations`: таблиця вимірювань у широкому форматі — один рядок на часовий відлік/вимірювальний запис;
- `labels`: окрема таблиця цільових міток/подій, якщо вони існують;
- `manifest`: метадані датасету, походження, часової частоти, одиниць, прав використання;
- `channels`: реєстр колонок і їхнього фізичного/семантичного змісту;
- `quality_report`: результати перевірки пропусків, дублікатів, часової послідовності, діапазонів і нерегулярності.

Не зберігати всі набори тільки у long format: для ML потрібна ефективна wide-матриця. Long/EAV-представлення можна створювати як експорт для бази TIMCON, але канонічний аналітичний формат — wide Parquet з manifest/channel registry.

### 3.2. Обов'язкові метадані на кожний рядок

| Поле | Тип | Призначення |
|---|---|---|
| `dataset_id` | string | `timcon`, `threew_v2`, `pronto`, `uci322`, `uci487`, `uci270` |
| `instance_id` | string | Файл, свердловина/екземпляр, експериментальний день або batch |
| `entity_id` | string/null | `well_id`, `sensor_array_id`, `module_id`, `run_id` тощо |
| `source_kind` | enum | `real`, `simulated`, `hand_drawn`, `laboratory`, `synthetic_injected`, `unknown` |
| `sample_index` | integer | Початковий порядковий індекс запису |
| `timestamp_utc` | datetime/null | Абсолютний час, лише якщо він є у джерелі |
| `relative_time_s` | float/null | Час від початку екземпляра, якщо доступний |
| `received_at_utc` | datetime/null | Час отримання сервером, для live TIMCON |
| `original_row_id` | string/null | Посилання на рядок/запис джерела |

`timestamp_utc` і `relative_time_s` не вигадувати. Для набору без абсолютного часу зберігати `sample_index` і `relative_time_s` з первинної колонки/частоти, якщо це дозволено структурою набору.

### 3.3. Канали вимірювання

Для кожної ознаки вести `ChannelSpec` з такими атрибутами:

```yaml
channel_id: pressure_upstream
canonical_name: pressure_upstream
source_name: P-MON-CKP
quantity: pressure
unit: Pa
sensor_type: pressure_transmitter
analyte: null
role: feature               # feature | context | target | label | metadata
is_model_feature: true
source_dataset: threew_v2
source_kind: real
expected_min: null
expected_max: null
unit_conversion: null
semantic_verified: true
notes: "Upstream pressure of production choke; use source dataset documentation"
```

Правила:
- `canonical_name` має бути стабільною назвою, незалежною від конкретного набору.
- `source_name` зберігає оригінальний тег/заголовок.
- `unit` обов'язкова, якщо одиниця відома; якщо ні — `unknown`, а не здогад.
- `role=target` або `role=label` означає, що поле не можна автоматично включати в матрицю ознак.
- `is_model_feature` встановлюється явно.
- конверсії одиниць документуються у конфігурації й тестуються окремо.
- первинне значення та одиниця з джерела зберігаються у raw/metadata; нормалізація не повинна стирати походження.

### 3.4. Мітки та захист від leakage

У `labels.parquet` (або окремому namespace таблиці) зберігати:
- `label_class` — тип небажаної події;
- `label_state` — робочий стан;
- `label_anomaly` — бінарна оцінка для узгодженої задачі, якщо її можна обґрунтовано сформувати;
- `label_source` — експертна, первинна, похідна, синтетична;
- `label_confidence` — лише якщо джерело її надає.

**Жодна з цих колонок не входить до `X_train`/`X_test`.** Метрики обчислювати після inference шляхом приєднання результатів до labels за ключами `dataset_id + instance_id + sample_index`.

Для UCI 322/487 концентрація газу та задані концентраційні рівні не є автоматично мітками несправності. Вони можуть бути контекстною змінною/референсом для окремого експерименту, але не повинні без обґрунтування трактуватися як anomaly labels.

---

## 4. Інтерфейс адаптера та CLI

### 4.1. Базовий інтерфейс адаптера

Створити `data_pipeline/adapters/base.py`. Орієнтовний контракт:

```python
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

class DatasetAdapter(ABC):
    dataset_id: str

    @abstractmethod
    def inspect(self, source: Path, config: dict[str, Any]) -> dict[str, Any]:
        """Return file inventory, columns, shapes, timestamps, and source metadata."""

    @abstractmethod
    def load(self, source: Path, config: dict[str, Any]):
        """Load original files without silently changing values or labels."""

    @abstractmethod
    def normalize(self, raw, config: dict[str, Any]):
        """Return DatasetBundle in canonical schema."""

    @abstractmethod
    def validate(self, bundle, config: dict[str, Any]):
        """Return validation report; fail on structural errors."""
```

Реєстр у `registry.py` пов'язує `dataset_id` з адаптером. Усі адаптери мають повертати однаковий контракт, але зберігати специфіку кожного джерела в manifest.

### 4.2. CLI команди

Зробити CLI на стандартному `argparse`, щоб не додавати непотрібну залежність:

```bash
# 1. Інвентаризація й читання метаданих без повної обробки
python -m data_pipeline.cli inspect --dataset threew_v2 --source data/raw/threew_v2

# 2. Імпорт у канонічний interim формат
python -m data_pipeline.cli import --dataset threew_v2 --source data/raw/threew_v2 --out data/interim/threew_v2

# 3. Валідація згенерованих канонічних файлів
python -m data_pipeline.cli validate --dataset threew_v2 --path data/interim/threew_v2

# 4. Підготовка набору для конкретного експерименту
python -m data_pipeline.cli prepare --dataset threew_v2 --config configs/experiments/threew_unsupervised.yaml

# 5. Запуск повного експерименту
python -m benchmark_experiments.run_experiment --config configs/experiments/threew_unsupervised.yaml

# 6. Перелік доступних наборів
python -m data_pipeline.cli list
```

Команди мають завершуватися ненульовим exit code при відсутніх файлах, непідтримуваній схемі, некоректних одиницях або порушенні обов'язкових перевірок. Заборонений мовчазний fallback на випадкові або синтетичні дані.

---

## 5. Специфіка адаптерів за наборами

### 5.1. 3W Dataset 2.0.0 — `threew.py`

**Першочерговий адаптер для нафтогазової тематики.**

Вхід:
- каталог версії 2.0.0 репозиторію Petrobras;
- `dataset/dataset.ini`;
- Parquet-файли в каталогах, назви яких відповідають класам подій.

Обов'язкова логіка:
1. Прочитати `dataset.ini`, а не покладатися на зашитий список колонок.
2. Зчитати кожен Parquet окремо; timestamp є індексом/часовим полем, привести його до `timestamp_utc` без зміни часу.
3. Зберегти `class` як `label_class`, `state` як `label_state` у окремій таблиці labels.
4. Визначити `source_kind` (real/simulated/hand_drawn) за метаданими/правилами конкретної версії та записати правило в manifest. Якщо джерело не можна визначити надійно — `unknown`, не вгадувати за змістом сигналу.
5. Визначити `entity_id`/`well_id` з метаданих або стабільного ідентифікатора, а не випадково розділяти рядки однієї свердловини між train/test.
6. Зберегти всі 27 змінних, навіть якщо деякі мають повністю або частково відсутні значення. Не видаляти колонки без опису.
7. Створити missing mask і статистику пропусків/заморожених каналів. 3W 2.0.0 має суттєві випадки відсутніх і заморожених змінних; це не просто "погані рядки", а характеристика набору.
8. У `X` використовувати тільки вимірювальні/process variables, а не `class`, `state`, instance filename, label-derived поля.
9. Додати режими експерименту: `real_only`; `real_plus_simulated`; `cross_source_generalization`.

Основні змінні 3W за конфігурацією версії 2.0.0:

- відкриття дроселів: `ABER-CKGL`, `ABER-CKP`;
- стани клапанів: `ESTADO-DHSV`, `ESTADO-M1`, `ESTADO-M2`, `ESTADO-PXO`, `ESTADO-SDV-GL`, `ESTADO-SDV-P`, `ESTADO-W1`, `ESTADO-W2`, `ESTADO-XO`;
- тиски: `P-ANULAR`, `P-JUS-BS`, `P-JUS-CKGL`, `P-JUS-CKP`, `P-MON-CKGL`, `P-MON-CKP`, `P-MON-SDV-P`, `P-PDG`, `PT-P`, `P-TPT`;
- витрати: `QBS`, `QGL`;
- температури: `T-JUS-CKP`, `T-MON-CKP`, `T-PDG`, `T-TPT`.

Класи подій за `dataset.ini` (потрібно імпортувати з конфігурації датасету, а не дублювати як приховану логіку): `NORMAL`, `ABRUPT_INCREASE_OF_BSW`, `SPURIOUS_CLOSURE_OF_DHSV`, `SEVERE_SLUGGING`, `FLOW_INSTABILITY`, `RAPID_PRODUCTIVITY_LOSS`, `QUICK_RESTRICTION_IN_PCK`, `SCALING_IN_PCK`, `HYDRATE_IN_PRODUCTION_LINE`, `HYDRATE_IN_SERVICE_LINE`.

Експериментальний протокол:
- навчання: тільки визначені як normal інтервали/екземпляри; мітка `NORMAL` використовується лише для вибору дозволеної train-підмножини, а не як ознака;
- перевірка: hold-out за свердловиною/екземпляром і за часом;
- оцінювання: class/state використовувати тільки після inference;
- обов'язково окремо звітувати результати на реальних екземплярах, симульованих екземплярах і hand-drawn екземплярах.

### 5.2. PRONTO — `pronto.py`

PRONTO має декілька синхронізованих, але різночастотних типів даних:
- процесні вимірювання — 1 Гц;
- журнали alarm/event/change — подієві;
- ультразвуковий потік — 10 кГц, записи тривалістю 60 с;
- високочастотний тиск — 5 кГц, записи тривалістю 60 с;
- відеофрагменти — 30–60 с;
- журнал операцій.

**Не зводити всі ці потоки до однієї частоти простим `resample`/`ffill`.**

Обов'язкова логіка:
1. Імпортувати процесні файли та зберегти їхню частоту 1 Гц.
2. Імпортувати високочастотні файли окремо, разом із часом старту, тривалістю й частотою дискретизації.
3. Для кожного 60-секундного фрагмента високочастотних сигналів сформувати агреговані ознаки: mean, std, median, quantile, RMS, peak-to-peak, спектральні/частотні ознаки за потреби. Усі ознаки мають посилатися на часовий інтервал-джерело.
4. Лише після цього зіставити агреговані high-frequency features з процесними 1-Hz інтервалами за явно заданою політикою.
5. Alarm/event/change logs та operation log імпортувати як окремі подієві таблиці. Перетворення їх на sample-level labels має бути налаштоване, задокументоване й протестоване.
6. Відео не включати в першу ML-версію; зберігати посилання/метадані для можливого подальшого мультимодального аналізу.
7. Не трактувати повітряно-водяний процес PRONTO як природний газ. Це зовнішня перевірка на промисловому багатофазному процесі.

Для відтворюваності зберегти `scenario_id`, `run_id`, `fault_id`, start/end event time, operation log reference і точну конверсію high-frequency pressure у bar(g), якщо така конверсія задана файлами/технічним звітом.

### 5.3. UCI 322 — `uci322.py`

Офіційна структура: два файли `ethylene_CO.txt` та `ethylene_methane.txt`; 19 колонок: час у секундах, задана концентрація одного компонента, задана концентрація етилену та 16 каналів сенсорного масиву. Частота сенсорних вимірювань — 100 Гц.

Обов'язково:
- зберегти файли окремими `instance_id`;
- розібрати header та підтвердити 19 колонок перевіркою;
- `time_seconds` зберігати в `relative_time_s`;
- концентрації зберігати як `context/target`, не включати у модель за замовчуванням;
- 16 каналів сенсорів — `feature`;
- якщо перераховуються показання сенсорів у kOhm за формулою з документації UCI, зберігати і вихідне значення, і перераховане значення/формулу;
- обробляти порціями (chunks), не читати понад 1,2 GB файлів у пам'ять одним кроком;
- для часового ML створити послідовні вікна без перетину між train і test;
- перевірити два варіанти: один сенсор/канал і багатовимірна матриця 16 каналів.

У датасеті немає готової мітки поломки сенсора. Експерименти anomaly detection мають спиратися на нормальну динаміку/референсні концентрації та контрольовані ін'єкції відмов (з окремою synthetic label), не називати зміни складу газу несправністю сенсора.

**Умови використання:** UCI на сторінці датасету вказує research-only use, commercial use excluded. Зберігати цю умову в manifest і не використовувати набір для комерційного застосування.

### 5.4. UCI 487 — `uci487.py`

Офіційна структура: 13 текстових файлів (вимірювальні дні), 20 колонок: час, концентрація CO, вологість, температура, витрата, напруга нагрівача й опір 14 газових сенсорів. Сенсорні дані записано з частотою 3,5 Гц; температура/вологість з reference sensor мають окрему частоту оновлення (описано 5 секунд).

Обов'язково:
- кожен день — окремий `instance_id`;
- прочитати оригінальний README, одиниці й назви колонок;
- канали `R1...R14` зберігати з одиницею MOhm, якщо це саме подане джерелом представлення;
- CO concentration — target/context, не включати до unsupervised `X` за замовчуванням;
- Humidity, Temperature, Flow rate, Heater voltage — контекстні або ознаки за окремо визначеним сценарієм;
- позначити нерівночастотні канали й виконувати часову синхронізацію тільки із заданим `tolerance`;
- не заповнювати контекстні сенсорні значення значеннями з майбутнього (backward fill/look-ahead);
- зробити окремі експерименти: (a) лише 14 сенсорів; (b) сенсори + environmental context; (c) cross-day transfer.

Не вважати зміну CO концентрації аномалією сенсора сама по собі: це контрольована зміна стимулу в експерименті. Для діагностики сенсора необхідно визначити залишок від очікуваної реакції або додати окрему контрольовану ін'єкцію sensor fault.

### 5.5. UCI 270 — `uci270.py`

Це набір для аналізу дрейфу газових сенсорів у часі, але **його структура принципово відрізняється від UCI 322**:
- 13 910 вимірювань;
- 16 сенсорів;
- 128 агрегованих ознак (8 ознак на сенсор);
- 10 файлів/batches, пов'язаних із часовими періодами вимірювання до 36 місяців;
- класи/концентрації газів є target/context.

Тому адаптер повинен:
1. Розібрати формат LibSVM/текстових batch-файлів.
2. Зберігати номер batch як `time_batch_id` і `instance_id`.
3. Відновити порядок ознак і mapping 128 columns → 8 feature families × 16 sensors за документацією.
4. Не вигадувати рівномірний timestamp або sampling rate.
5. Використовувати набір для міжпакетного дрейфу, domain shift, стабільності кластеризації та перенесення моделі між batch.
6. Не використовувати його для оцінки Hurst/DFA на сирому часовому ряді — первинних сирих сигналів у цій таблиці немає.
7. Розбивати train/test за batch або часовим порядком, не випадково по рядках, якщо метою є оцінювання drift generalization.

UCI вказує research-only use, commercial use excluded, та вимагає цитувати відповідні першоджерела, зазначені на сторінці набору.

### 5.6. TIMCON — `timcon_txt.py` і `timcon_csv.py`

Джерела:
- сирі файли `data/*.txt`;
- похідні `data.csv`, `data_clean.csv`, `data_with_attacks.csv`;
- експорт live telemetry із БД/REST API, якщо така історія збережена.

Обов'язково:
1. Зберігати оригінальні TXT без змін.
2. Конвертувати один вимірювальний record у один рядок, прив'язаний до timestamp з джерела.
3. Якщо рядок містить окремі timestamp для різних каналів — зберігати channel-level time, а не примусово об'єднувати в один час без правила.
4. Визначити справжній інтервал дискретизації окремо для кожного файла/каналу. Не називати дані 1 Гц або 1-секундними, якщо це не підтверджено.
5. Не підміняти пропуски нулями. Створювати missing mask і звіт.
6. Виправити семантику `GAZ Mehtan` (див. §1.3).
7. Зберігати `Relay_Temperature` як окремий канал температури вузла/реле; не об'єднувати з температурою середовища.
8. Для `data_with_attacks.csv` додати provenance `source_kind=synthetic_injected` і окремий журнал ін'єкції (тип, час, величина, seed). Не подавати його як повністю реальний лог.
9. Порівнювати власний TIMCON із зовнішніми наборами через однакові функції/алгоритми, але не вимагати однакового набору фізичних каналів.

---

## 6. Конфігурації та метадані

### 6.1. `configs/datasets/threew_v2.yaml` — приклад

```yaml
dataset_id: threew_v2
adapter: threew_v2
version: "2.0.0"
source_url: "https://github.com/petrobras/3W"
article_doi: "10.1038/s41597-026-07225-z"
license: "CC-BY-4.0"
source_kind_policy: "read_from_instance_metadata_or_mark_unknown"
native_frequency_hz: 1.0
time_column: "timestamp_index"
label_columns:
  class: label_class
  state: label_state
feature_exclude:
  - class
  - state
  - label_class
  - label_state
missing_policy:
  preserve_mask: true
  max_missing_fraction_per_channel: 1.0
  never_fill_with_zero: true
splitting:
  strategy: leave_entity_out_then_chronological
  group_key: entity_id
```

### 6.2. `configs/datasets/uci322.yaml` — приклад

```yaml
dataset_id: uci322
adapter: uci322
version: "uci-repository-snapshot"
source_url: "https://archive.ics.uci.edu/dataset/322/gas"
doi: "10.24432/C5WP4C"
license: "UCI page: CC BY 4.0; page also states research-only / no commercial use"
files:
  - ethylene_CO.txt
  - ethylene_methane.txt
sampling_rate_hz: 100
n_sensor_channels: 16
relative_time_column: 0
context_columns:
  - gas_concentration_1_ppm
  - ethylene_concentration_ppm
feature_columns: "sensor_01..sensor_16"
feature_exclude_context_by_default: true
chunk_rows: 250000
splitting:
  strategy: file_and_chronological_blocks
  prevent_window_overlap: true
```

### 6.3. Реєстр каналів `configs/channels/channel_registry.yaml`

Реєстр має підтримувати не лише глобальні канали (`temperature`, `pressure`), а й специфічні технологічні змінні (`P-PDG`, `QGL`, `R1`, `sensor_12_resistance`). Не можна зводити різні фізичні величини до однієї канонічної назви тільки тому, що вони мають однакову одиницю.

Приклад:

```yaml
channels:
  ambient_temperature:
    quantity: temperature
    canonical_unit: degC
    aliases: [Temperature, temp, b_temp, c_temp]
  relative_humidity:
    quantity: relative_humidity
    canonical_unit: percent
    aliases: [Humidity, hum, b_hum, c_hum]
  barometric_pressure:
    quantity: pressure
    canonical_unit: hPa
    aliases: [Pressure, pres, c_pres]
  gas_sensor_reading:
    quantity: gas_sensor_response
    canonical_unit: source_reported
    aliases: ["GAZ Mehtan", CO2_ppm, b_gaz, c_co2]
    analyte: unknown
    semantic_verified: false
```

Aliases не означають автоматичну фізичну еквівалентність. Наприклад, `CO2_ppm` зі старого TIMCON CSV не повинен автоматично зливатися з `CO` у UCI487 або `Methane conc` у UCI322.

---

## 7. Попередня обробка та часові ряди

### 7.1. Часова синхронізація

Розробити `normalization.py` із такими функціями:
- parse absolute timestamps за явним форматом і timezone;
- relative-time parsing;
- перевірка монотонності часу;
- пошук дублікатів і пропущених інтервалів;
- оцінка фактичної частоти й jitter;
- align/asof join із параметром `tolerance`;
- агрегування high-frequency windows;
- збереження вихідного та приведеного часу.

У звіті для кожного каналу вказувати median/mean/min/max інтервалу між вимірюваннями, коефіцієнт варіації інтервалів, кількість дублікатів, gaps і частку missing.

### 7.2. Missing data

Не використовувати універсальний `ffill().bfill()` для всіх джерел. Реалізувати політики:
- `preserve`: залишити NaN + missing mask;
- `ffill_limited`: лише для явно дозволених каналів і максимального gap;
- `interpolate_train_only`: тільки для спеціального дослідження реконструкції; зберігати окрему маску й provenance;
- `drop_window`: виключати вікна, де пропуск перевищує встановлену межу.

Імпутер/параметри реконструкції fit-яться лише на train. У потоковому/каузальному експерименті не використовувати майбутні значення.

### 7.3. Масштабування та перетворення одиниць

- Фізичне перетворення одиниць (наприклад, kPa → Pa) має бути окремим від статистичного scaling.
- `StandardScaler`, `RobustScaler`, `MinMaxScaler` fit лише на train.
- Зберігати параметри fit у `preprocessing.json`.
- Для сенсорних каналів із різним діапазоном не використовувати сирі відстані без scaling.
- Ніколи не масштабувати разом feature та label/context columns.

### 7.4. Фрактальні/часові ознаки

Реалізувати `features/temporal.py` з:
- DFA exponent та diagnostics (масштаби, F(n), R²/fit quality);
- Hurst/R-S як окремий estimator, не підміняти DFA тим самим результатом;
- windowed H(t) і dH/dt;
- lag, difference, rolling mean/std/MAD;
- spectral/wavelet features лише за окремою постановкою.

Обов'язкові правила:
- не обчислювати Hurst для короткого вікна без мінімального обсягу й валідної кількості масштабів;
- повертати `NaN`/status `insufficient_data`, а не за замовчуванням 0.5 як ніби виміряне значення;
- виводити діагностику лінійності log-log fit;
- вибір window/scales обґрунтовувати окремо для частоти 1 Гц, 3.5 Гц і 100 Гц;
- порівнювати часові ознаки на однакових часових тривалостях, а не просто на однаковій кількості відліків між різними частотами.

---

## 8. Моделі, спільний інтерфейс і онлайн-режим

### 8.1. Єдина схема алгоритму

У `benchmark_experiments/algorithms.py` визначити спільний інтерфейс:

```python
class AnomalyModel:
    def fit(self, X_train, *, metadata=None): ...
    def score_samples(self, X): ...  # більший score = більш аномально
    def predict(self, X, threshold=None): ...
    def save(self, path): ...
    @classmethod
    def load(cls, path): ...
```

Для кожного алгоритму зберігати:
- версію/параметри;
- feature list і порядок;
- scaler/imputer;
- спосіб одержання anomaly score;
- threshold selection protocol;
- random seed;
- бібліотечні версії.

### 8.2. Обов'язковий мінімальний набір для порівняння

1. Статичний і rolling 3σ — baseline.
2. Robust rolling median/MAD — baseline до одиничних викидів.
3. Isolation Forest — unsupervised baseline.
4. DBSCAN — offline clustering/noise baseline; не заявляти online prediction без додаткового механізму.
5. Autoencoder — reconstruction-based baseline.
6. SOM — за наявності окремої реалізації/параметризації.
7. Статистично-фрактальні ознаки (DFA/Hurst) — як окремий метод/feature augmenter.
8. Ансамбль/feature fusion — тільки після чіткого опису score normalization і threshold.
9. DEC — факультативний порівняльний/допоміжний варіант, не обов'язково центральна модель дисертації.

VAE, TCN, LSTM та інші складні моделі додавати після того, як baseline pipeline і протокол оцінювання стабільно працюють. Не робити кількість алгоритмів самоціллю.

### 8.3. Виправлення `app/ml/engine.py`

До підключення live inference:
- зберігати `feature_names_` у моделі;
- виключати `id`, `timestamp`, `agent_id`, `device_id`, labels, status fields і нечислові метадані;
- приймати `DataFrame` із точною schema, а не довільний словник;
- вирівнювати колонки за збереженим порядком;
- явно обробляти missing features;
- поріг AE визначати з validation-normal scores, зберігати в artifact;
- DBSCAN залишити batch-only або додати окремо протестований online mapping;
- створити stateful window buffer для часових ознак;
- додати тест, який перевіряє, що model.fit і model.predict отримують однаковий склад/порядок ознак.

### 8.4. Межі онлайн-інтеграції

Перший пріоритет — offline research pipeline. Після його валідації:
- TIMCON live stream формує той самий `ChannelSpec`;
- `WindowBuffer` накопичує часовий контекст;
- online detector отримує канонічне вікно та feature vector;
- alert містить dataset/device/module, timestamp вимірювання, source timestamp, anomaly score, model version і reason codes;
- мережеве приймання залишається незалежним від ML-компонента.

Не запускати важкі імпорти UCI/3W/PRONTO або batch DBSCAN у процесі оброблення кожного MQTT-повідомлення.

---

## 9. План експериментів у межах дисертації

### E1. 3W — нафтогазові свердловини

**Мета:** оцінити здатність моделей виявляти відхилення/небажані події в багатопараметричних рядах свердловини.

Порівняння:
- univariate vs multivariate;
- IF, AE, SOM/DBSCAN batch;
- raw features vs time-window features;
- raw features vs cross-channel consistency features;
- optional physical/process constraints;
- ablation: без temporal/fractal features, без cross-channel block, full configuration.

Split:
- group/leave-one-well-out, де доступна достовірна well identity;
- chronological split усередині екземпляра;
- окремі таблиці для real, simulated, hand-drawn;
- заборонено випадково розкидати сусідні записи одного екземпляра між train і test.

Оцінювання:
- ROC-AUC і PR-AUC за наявності валідних міток;
- Precision, Recall, F1;
- event-based recall;
- detection delay/lead time;
- false alarms per hour/day або per run;
- результати окремо за типами подій та source_kind.

### E2. PRONTO — багаточастотний багатофазний процес

**Мета:** перевірити оброблення гетерогенних потоків та використання high-frequency features разом із 1-Hz process data.

Етапи:
1. process-only 1-Hz baseline;
2. додавання агрегованих ultrasonic features;
3. додавання агрегованих high-frequency pressure features;
4. додавання event/alarm/context;
5. абляція кожного джерела.

Усі дані мають бути синхронізовані за часовими інтервалами та scenario/run id. Не включати operation log/label у модель як ознаку, якщо це інформація про вже відому несправність.

### E3. UCI 322 — 100-Hz газосенсорний масив

**Мета:** перевірити стабільність багатоканального аналізу на великій вибірці, реакцію на зміну газового стимулу, сенсорну варіабельність і керовані відмови.

Експерименти:
- один канал vs 16 каналів;
- навчання на одному gas-mixture file, тест на іншому (лише як transfer/domain shift, не як тотожний фізичний розподіл);
- injection: frozen channel, gain drift, offset drift, spike, dropout — окремо генерувати labels;
- вимірювати вартість оброблення великих потоків і розмір часових вікон.

### E4. UCI 487 — 3.5-Hz сенсорний масив із контекстом

**Мета:** перевірити користь контекстних параметрів середовища.

Порівняти:
- тільки 14 sensor resistance channels;
- 14 sensors + temperature/humidity/flow/heater context;
- leave-one-day-out / cross-day transfer;
- fault injection на окремих сенсорних каналах.

Оскільки CO concentration — експериментальний стимул/target, зміна CO не є автоматичною аномалією чи відмовою.

### E5. UCI 270 — міжпакетний дрейф

**Мета:** оцінити domain drift і стабільність моделі між різними часовими пакетами.

Порівняти:
- навчання на ранніх batch, тест на пізніх;
- адаптацію scaler/моделі на train-only частині нового batch;
- change in score distribution;
- unsupervised domain drift indicators.

Не включати DFA/Hurst на рівні raw time series, оскільки набір надає 128 агрегованих ознак на вимірювання.

### E6. TIMCON — власні багатопараметричні вимірювання

**Мета:** перевірити, що той самий конвеєр реально працює на власних експериментальних модулях.

Обов'язково:
- сформувати паспорт кожного модуля й сенсорного каналу;
- перевірити семантику газового сенсора й одиниці;
- зафіксувати фактичну частоту кожного каналу;
- забезпечити синхронізацію й журнал пропусків;
- збирати тривалішу історію, ніж поточний короткий історичний лог, якщо потрібен статистично надійний DFA/Hurst;
- проводити окремі контрольовані сценарії: стабільний режим, ступінчаста зміна, повільний drift, frozen sensor, dropout, шум, зміщення, несинхронність;
- кожну ін'єкцію маркувати `synthetic_injected`/`controlled_fault`, не змішувати з природною поведінкою.

---

## 10. Єдиний протокол оцінювання

Для кожного експериментального запуску обов'язково зберігати:

1. `experiment_id`, дату, commit SHA TIMCON;
2. dataset id/version, список вхідних файлів і SHA256;
3. source_kind/instance_id/entity_id;
4. список model features та виключених label/context columns;
5. split strategy й exact instance/time ranges;
6. preprocessing parameters, fitted only on train;
7. window size, step, physical duration of window;
8. algorithm name/version/hyperparameters/seed;
9. threshold selection method;
10. predictions/scores із посиланням на source row;
11. metrics.json і report.md;
12. час виконання, RAM/CPU/GPU за можливості.

### 10.1. Метрики

| Група | Метрика | Призначення |
|---|---|---|
| Ранжування | ROC-AUC | Роздільна здатність anomaly score за наявності labels |
| Незбалансовані дані | PR-AUC | Менш оманлива картина за рідкісних подій |
| Порогова класифікація | Precision, Recall, F1 | Якість після фіксації порога |
| Подієва | Event recall / event precision | Чи виявлена подія, а не лише окремі точки |
| Часова | Detection delay / lead time | Час від початку події до першого валідного сигналу |
| Експлуатаційна | False alarms per hour/day/run | Практична частота хибних тривог |
| Обчислювальна | Latency, throughput, RAM | Придатність для TIMCON/edge/streaming |
| Стійкість | Score stability across seeds/entities | Відтворюваність між екземплярами |

Не порівнювати F1 із різних датасетів як одну пряму шкалу. Порівняння алгоритмів проводити всередині одного набору, однієї split-схеми й одного протоколу threshold selection.

### 10.2. Ablation study

Мінімальний набір варіантів:

- A0: базові статистичні ознаки;
- A1: A0 + часові/лагові ознаки;
- A2: A1 + DFA/Hurst features;
- A3: A1 + міжканальна узгодженість;
- A4: A1 + доступні фізичні/process constraints;
- A5: A1 + A2 + A3 + A4;
- A6: A5 + optional DEC component.

Для UCI gas sensor arrays фізичний блок може бути відсутній або обмежений моделлю response/context; це має бути прямо зазначено, а не компенсовано штучною формулою балансу.

---

## 11. Конфігурація запуску експерименту

Приклад `configs/experiments/threew_unsupervised.yaml`:

```yaml
experiment_id: threew_if_ae_temporal_v1
dataset:
  id: threew_v2
  source_dir: data/raw/threew_v2
  source_kind_filter: [real]
  instances: all
  preserve_instances: true

features:
  exclude_roles: [label, target, metadata]
  use_process_variables: true
  add_lags: true
  add_rolling_stats: true
  add_dfa: true
  add_hurst: true
  add_cross_channel: true
  add_physics_constraints: false  # enable only when defined/validated for this dataset

split:
  strategy: leave_entity_out
  group_column: entity_id
  chronological_within_group: true
  train_fraction: 0.60
  validation_fraction: 0.20
  test_fraction: 0.20
  random_seed: 42

preprocessing:
  imputation: preserve_nan_then_train_fitted
  scaler: robust
  fit_only_on_train: true

algorithms:
  - name: isolation_forest
    params: {n_estimators: 300, contamination: auto, random_state: 42}
  - name: autoencoder
    params: {latent_dim: 8, epochs: 100, batch_size: 256}
  - name: robust_3sigma
    params: {window: 60, k: 3.0}

threshold:
  method: validation_quantile
  quantile: 0.995

metrics:
  - roc_auc
  - pr_auc
  - precision
  - recall
  - f1
  - event_recall
  - detection_delay
  - false_alarms_per_hour

output:
  root: runs
  save_predictions: true
  save_figures: true
  save_report_md: true
```

Цей конфіг — приклад структури, а не остаточно налаштовані параметри для кожного датасету. Порогові значення й вікна потрібно визначати у попередньому validation experiment і фіксувати до тесту.

---

## 12. Залежності

Не додавати всі дослідницькі бібліотеки до production requirements без потреби. Створити `requirements-research.txt`, який встановлюється окремо:

```text
-r requirements.txt
pyarrow>=15
PyYAML>=6
scipy>=1.11
matplotlib>=3.8
ucimlrepo>=0.0.7   # optional; для metadata/деяких UCI loaders
```

Якщо `pint` буде використано для конверсії одиниць, додати його явно й зафіксувати версію. Для першої версії можна застосувати простий протестований unit registry у YAML, але не реалізовувати неоднозначні конверсії вручну без тестів.

Версії залежностей зафіксувати після успішного тестування на фактичному середовищі розробки. Усі експерименти мають виводити `pip freeze`/версії бібліотек у run manifest.

---

## 13. Тести та критерії приймання

### 13.1. Unit tests адаптерів

- 3W: читання маленького тестового Parquet, розділення labels/features, timestamp index, NaN mask, source_kind.
- PRONTO: окремі process/high-frequency/event fixtures, агрегація 60-sec high-frequency clip у віконні ознаки, коректне timestamp alignment.
- UCI322: розбір 19 колонок, 16 sensor channels, 100-Hz relative time, chunked read.
- UCI487: розбір 20 колонок, 14 sensor channels, контекстні канали, 3.5-Hz time axis, незалежний update interval для reference T/RH.
- UCI270: розбір LibSVM-like рядка, 128 ознак, batch id, відсутність fabricated timestamps.
- TIMCON TXT: правильне групування записів, збереження timestamp, незаповнені значення залишаються missing, gas field не називається CO₂ без верифікації.

### 13.2. Integration tests

1. `inspect -> import -> validate -> prepare` проходить на малих fixtures кожного набору.
2. Повторний імпорт того самого джерела дає той самий canonical checksum при тій самій версії адаптера.
3. Відсутній файл не породжує synthetic fallback.
4. `label_class`, `label_state`, концентрації-target і injected labels не потрапляють у `X`.
5. Scaler/imputer fit only train; unit test змінює статистику test і перевіряє, що train scaler не змінюється.
6. Вікна train/test не перетинаються за вихідними sample indices.
7. При різних частотах PRONTO не відбувається неявний upsample/downsample.
8. Model.fit і model.predict використовують один і той самий feature schema.
9. У кожному звіті є dataset version, source file hashes, source_kind, split, model params, software version.

### 13.3. Критерії готовності для дисертаційних експериментів

**Мінімальний рівень (MVP):**
- працюють адаптери TIMCON, 3W, UCI322, UCI487, UCI270;
- PRONTO імпортується хоча б на рівні process 1-Hz + alarms/events; high-frequency adapter окремо валідований;
- canonical Parquet і manifests формуються автоматично;
- feature/label separation протестована;
- один універсальний experiment runner виконує IF, AE, baseline 3σ і temporal/cross-channel features;
- результати повторюються на тому самому commit/data/config.

**Повний рівень:**
- PRONTO high-frequency features інтегровані та перевірені;
- додані DBSCAN/SOM як batch/offline algorithms;
- додано ablation study;
- додані event-level і false-alarm-rate metrics;
- online TIMCON використовує той самий channel registry та window feature contract;
- дашборд показує звіти/прогнози без блокування приймання телеметрії.

---

## 14. Послідовність реалізації

### Етап 0 — зафіксувати базову версію

- записати поточний commit SHA;
- створити окрему гілку `feature/dataset-pipeline`;
- зафіксувати поточні результати/тести, щоб мати baseline;
- додати цей документ до кореня репозиторію.

### Етап 1 — контракт і registry

- створити `data_pipeline/contracts.py`, `registry.py`, `provenance.py`;
- створити channel registry;
- створити manifest schema та validation rules;
- додати маленькі fixture datasets.

### Етап 2 — імпорт і нормалізація

Рекомендований порядок:
1. TIMCON TXT/CSV — перевірка власних даних і виправлення газового tag mapping;
2. 3W — ключовий нафтогазовий benchmark;
3. UCI322 — високочастотний газосенсорний набір;
4. UCI487 — мультипараметричний сенсорний набір із контекстом;
5. UCI270 — окремий batch-drift adapter;
6. PRONTO — спочатку process data, потім high-frequency streams та events.

### Етап 3 — коректне ML-передоброблення

- train-only preprocessing;
- windowing;
- feature/label separation;
- channel mapping;
- time alignment;
- train/test split policies.

### Етап 4 — спільний experiment runner

- common algorithm interface;
- thresholds;
- metrics;
- run manifest;
- figure/report generation.

### Етап 5 — інтеграція з TIMCON live runtime

- channel registry доступний live API;
- розділити sample time та receive time;
- window buffer;
- моделі зі збереженим feature schema;
- alerts з model id/reason codes;
- відокремити приймання телеметрії від обчислювально важкого batch analysis.

### Етап 6 — наукова валідація

- E1–E6 за розділом 9;
- ablation study;
- повтори з різними seed;
- аналіз міжсвердловинного/міждатасетного перенесення;
- документування негативних/неоднозначних результатів.

---

## 15. Що не робити в межах цього доопрацювання

- Не переписувати TIMCON з нуля.
- Не замінювати поточну FastAPI/MQTT архітектуру без обґрунтованої необхідності.
- Не вбудовувати повні UCI/3W/PRONTO raw datasets у вебсервер або production database.
- Не об'єднувати всі канали одним словником лише за схожими назвами.
- Не трактувати будь-яку незвичну сенсорну відповідь як фізичну несправність.
- Не використовувати labels/концентрації/events у навчанні unsupervised-моделі, якщо експеримент не є явно supervised/semisupervised.
- Не заявляти, що PRONTO є набором вимірювань природного газу.
- Не заявляти, що UCI270 містить сирі безперервні 16-канальні ряди.
- Не називати `GAZ Mehtan` підтвердженим каналом метану або CO₂ без документації сенсора.
- Не подавати synthetic injected anomalies як природні реальні несправності.
- Не фіксувати числову перевагу методу без відтворюваного протоколу та результатів.

---

## 16. Посилання на джерела даних і документацію

### Репозиторій TIMCON

- TIMCON: <https://github.com/TIMCON23/timcon>
- README: <https://github.com/TIMCON23/timcon/blob/main/README.md>
- ML engine: <https://github.com/TIMCON23/timcon/blob/main/app/ml/engine.py>
- Server: <https://github.com/TIMCON23/timcon/blob/main/app/main.py>
- Schemas: <https://github.com/TIMCON23/timcon/blob/main/app/schemas.py>
- DB models: <https://github.com/TIMCON23/timcon/blob/main/app/db/models.py>
- TXT converter: <https://github.com/TIMCON23/timcon/blob/main/convert_txt_to_csv.py>
- Multivariate anomaly script: <https://github.com/TIMCON23/timcon/blob/main/multivariate_anomaly_detection.py>

### Зовнішні датасети

1. **3W Dataset 2.0.0:** Vaz Vargas, R. E., de Melo Junior, A. J., de Campos Lima, C. B., et al. (2026). *3W Dataset 2.0.0: a realistic and public dataset with rare undesirable real events in oil wells*. Scientific Data, 13, 949. DOI: <https://doi.org/10.1038/s41597-026-07225-z>. Репозиторій/дані: <https://github.com/petrobras/3W>. Дані мають CC BY 4.0; дотримуватися атрибуції й зазначати зміни.
2. **PRONTO:** Stief, A., Tan, R., Cao, Y., Ottewill, J. R., Thornhill, N. F., & Baranowski, J. (2019). *A heterogeneous benchmark dataset for data analytics: Multiphase flow facility case study*. Journal of Process Control, 79, 41–55. DOI: <https://doi.org/10.1016/j.jprocont.2019.04.009>. Dataset DOI: <https://doi.org/10.5281/zenodo.1341583>. За описом джерела — CC BY.
3. **UCI 322:** Fonollosa, J. (2015). *Gas sensor array under dynamic gas mixtures*. UCI Machine Learning Repository. DOI: <https://doi.org/10.24432/C5WP4C>. URL: <https://archive.ics.uci.edu/dataset/322/gas>. На сторінці є обмеження research-only / no commercial use; перевіряти умови перед повторним поширенням.
4. **UCI 487:** Burgus, J. (2018). *Gas sensor array temperature modulation*. UCI Machine Learning Repository. DOI: <https://doi.org/10.24432/C5S302>. URL: <https://archive.ics.uci.edu/dataset/487/gas%2Bsensor%2Barray%2Btemperature%2Bmodulation>. Ліцензія сторінки: CC BY 4.0.
5. **UCI 270:** *Gas Sensor Array Drift at Different Concentrations*. UCI Machine Learning Repository. URL: <https://archive.ics.uci.edu/dataset/270/gas%2Bsensor%2Barray%2Bdrift%2Bdataset>. Сторінка зазначає research-only / no commercial use та обов'язкове цитування вказаних першоджерел.

### Опис PRONTO для синхронізації

У публікації PRONTO наведено такі частоти: process measurements — 1 Hz; event/alarm logs — event-driven; ultrasonic flow — 10 kHz у 60-секундних записах; high-frequency pressure — 5 kHz у 60-секундних записах; video — 30–60 s. Джерело: <https://doi.org/10.1016/j.jprocont.2019.04.009>.

---

## 17. Підсумковий критерій готовності

TIMCON можна вважати готовим до систематичного використання в експериментальній частині дисертації, коли будь-який дослідник зможе:

1. отримати оригінальний набір даних і його офіційну версію;
2. виконати одну CLI-команду імпорту через потрібний adapter;
3. отримати валідований Parquet + manifest + channel registry;
4. запустити затверджений YAML experiment config;
5. отримати predictions, metrics, figures і `report.md`;
6. повторити той самий результат на тому самому commit, конфігурації та вхідних файлах;
7. довести, що labels, майбутні дані й тестова статистика не потрапили в навчання;
8. чітко визначити, які дані були реальними, симульованими, реконструйованими або штучно модифікованими.

**Головний результат цього доопрацювання** — не просто підтримка кількох форматів CSV/Parquet, а відтворювана платформа для порівняння алгоритмів на різних за фізичною природою багатопараметричних вимірювальних даних із збереженням їхнього походження, часової структури, одиниць, міток і меж застосовності.
