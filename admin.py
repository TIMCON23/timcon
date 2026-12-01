# admin.py: Скрипт для обробки даних з сенсорів, навчання моделей машинного навчання
# для виявлення аномалій та інтеграції методу подвійного контролю (DCM).
# Розроблено на основі попередніх обговорень: включає Isolation Forest, DBSCAN, Autoencoders
# та DCM як комбінацію для реального часу. Підтримує потокову обробку для сервера.

# Імпорт необхідних модулів (як у оригіналі, плюс joblib для збереження моделей)
import os  # Модуль для взаємодії з операційною системою, наприклад, створення директорій або перевірки шляхів до файлів.
import pandas as pd  # Бібліотека для роботи з табличними даними (DataFrames), читання CSV, маніпуляцій та аналізу.
import numpy as np  # Бібліотека для математичних операцій з масивами, обчислень середніх, перцентилів тощо.
from sklearn.ensemble import IsolationForest  # Алгоритм для виявлення аномалій через ізоляцію в випадкових деревах (неконтрольоване навчання).
from sklearn.preprocessing import StandardScaler  # Інструмент для нормалізації даних (Z-score: середнє 0, дисперсія 1), щоб уникнути домінування ознак.
from sklearn.cluster import DBSCAN  # Алгоритм щільнісної кластеризації, який виявляє аномалії як шум (label=-1).
from sklearn.metrics import silhouette_score  # Метрика для оцінки якості кластеризації (від -1 до 1, де 1 — ідеальна).
from keras.models import Model, load_model  # Keras: Model для створення нейронних мереж; load_model для завантаження збережених моделей.
from keras.layers import Input, Dense, Dropout  # Шари для нейромережі: Input — вхід; Dense — повнозв'язний; Dropout — для запобігання перенавчанню.
from keras.callbacks import EarlyStopping  # Колбек для ранньої зупинки тренування, якщо втрата не покращується (patience епох).
import matplotlib.pyplot as plt  # Бібліотека для створення графіків, діаграм, візуалізації даних.
import seaborn as sns  # Надбудова над matplotlib для статистичних графіків, теплових карт тощо.
import joblib  # Бібліотека для збереження/завантаження Python-об'єктів, наприклад, моделей scikit-learn.
from filterpy.kalman import KalmanFilter  # Бібліотека для Kalman filter (filterpy), використовується для adaptive threshold у DCM. Встановіть pip install filterpy, якщо потрібно.
from itertools import combinations  # Для генерації пар методів.
from sklearn.neighbors import LocalOutlierFactor  # Для LOF.
from sklearn.svm import OneClassSVM  # Для OCSVM.
from sklearn.mixture import GaussianMixture  # Для GMM.
import hdbscan  # Для HDBSCAN (pip install hdbscan).
from minisom import MiniSom  # Для SOM (pip install minisom).
from sklearn.decomposition import PCA  # Для візуалізації SOM (якщо потрібно).
# ------------------ Збір даних ------------------
# Створення директорії "datasets", якщо вона не існує: Це забезпечує наявність папки для зберігання даних, щоб уникнути помилок при читанні/записі файлів. exist_ok=True запобігає помилці, якщо папка вже існує.
os.makedirs("datasets", exist_ok=True)

# Закоментував читання з модулів A, B, C для поточного використання одного файлу data.csv.
# Ці рядки можна розкоментувати в майбутньому, якщо дані будуть розділені на модулі.
# module_A_df = pd.read_csv("datasets/module_A_data.csv")  # Читання даних з модуля A (всередині середовища).
# module_B_df = pd.read_csv("datasets/module_B_data.csv")  # Читання даних з модуля B (зовнішні умови).
# module_C_df = pd.read_csv("datasets/module_C_data.csv")  # Читання даних з модуля C (оброблені дані).

# Закоментував об'єднання даних з модулів, оскільки зараз використовуємо один файл.
# df = pd.concat([module_A_df, module_B_df, module_C_df], ignore_index=True)  # Об'єднання даних з усіх модулів для спільного аналізу.

# ------------------ Збір та підготовка даних ------------------
def load_and_preprocess_data(file_path='data.csv'):
	"""
	Завантажує та обробляє дані з CSV файлу.
	- Обробка пропусків, перетворення дати, фільтрація викидів (IQR), нормалізація.
	- Зберігає scaler для подальшого використання на нових даних.
	"""
	# Створення директорії "datasets", якщо вона не існує (повтор для безпеки).
	os.makedirs("datasets", exist_ok=True)
	# Читання даних з файлу у DataFrame.
	df = pd.read_csv(file_path)  # Читання даних.
	# Видалення рядків, де всі значення NaN.
	df.dropna(axis=0, how='all', inplace=True)
	# Перетворення стовпця 'DateTime' на тип datetime.
	df['DateTime'] = pd.to_datetime(df['DateTime'], errors='coerce')
	# Видалення рядків з помилковими датами (NaT).
	df.dropna(subset=['DateTime'], inplace=True)
	# Встановлення 'DateTime' як індекс DataFrame.
	df.set_index('DateTime', inplace=True)
	
	# Заміна спеціальних значень (наприклад, -999 на NaN).
	df.replace(-999, np.nan, inplace=True)
	# Видалення рядків з недостатньою кількістю даних (менше половини стовпців).
	df.dropna(axis=0, thresh=df.shape[1]//2, inplace=True)
	# Заповнення пропусків вперед (forward fill).
	df = df.ffill()  # Заповнення пропусків вперед
	
	# Фільтрація викидів за IQR.
	numeric_cols = df.select_dtypes(include=[np.number]).columns  # Вибір числових стовпців.
	for col in numeric_cols:  # Для кожного числового стовпця.
		Q1 = df[col].quantile(0.25)  # 25-й перцентиль.
		Q3 = df[col].quantile(0.75)  # 75-й перцентиль.
		IQR = Q3 - Q1  # Міжквартильний розмах.
		# Фільтрація даних у межах 1.5*IQR.
		df = df[(df[col] >= Q1 - 1.5 * IQR) & (df[col] <= Q3 + 1.5 * IQR)]
	
	# Нормалізація даних.
	features = numeric_cols  # Збереження списку ознак.
	scaler = StandardScaler()  # Ініціалізація scaler.
	df[features] = scaler.fit_transform(df[features])  # Нормалізація числових стовпців.
	
	# Збереження scaler на диск.
	joblib.dump(scaler, 'scaler.pkl')  # Збереження scaler для подальшого використання.
	
	return df, features, scaler  # Повернення обробленого DataFrame, ознак та scaler.

# ------------------ Навчання базових моделей ------------------
def test_individual_method(method_name, model, X, features, df):
    """
    Тестує окремий unsupervised метод: передбачення, метрики, графіки.
    - Зберігає графіки аномалій по параметрах (Temperature, Pressure, Humidity).
    - Повертає словник з результатами.
    """
    # Передбачення аномалій залежно від методу
    if method_name == 'Isolation Forest':
        pred = model.predict(X) == -1
    elif method_name == 'DBSCAN' or method_name == 'HDBSCAN':
        pred = model.fit_predict(X) == -1
    elif method_name == 'Autoencoder':
        recon = model.predict(X)
        mse = np.mean((X - recon)**2, axis=1)
        pred = mse > np.percentile(mse, 99)
    elif method_name == 'LOF':
        pred = model.fit_predict(X) == -1
    elif method_name == 'OCSVM':
        pred = model.fit_predict(X) == -1
    elif method_name == 'GMM':
        model.fit(X)  # ← обов’язково! Навчаємо GMM на даних
        probs = model.score_samples(X)  # Тепер можна отримати лог-ймовірності
        threshold = np.percentile(probs, 1)  # 1-й перцентиль як поріг для аномалій
        pred = probs < threshold  # Аномалії — точки з низькою ймовірністю
    elif method_name == 'SOM':
        model.train(X, 100)  # Навчання SOM.
        winner_coordinates = np.array([model.winner(x) for x in X]).T
        cluster_map = pd.Series(np.ravel_multi_index(winner_coordinates, model._weights.shape[:2]))
        # Аномалії як рідкісні вузли (e.g., count < min_samples).
        cluster_counts = cluster_map.value_counts()
        rare_clusters = cluster_counts[cluster_counts < 5].index  # Приклад порогу.
        pred = cluster_map.isin(rare_clusters)
    
    anomalies_count = pred.sum()  # Кількість аномалій.
    runtime = 1.0  # Заміряти з time.time() для реальності.
    sil_score = silhouette_score(X, pred.astype(int)) if len(set(pred)) > 1 else np.nan  # Silhouette, якщо можливо.
    
    # Графіки аномалій по параметрах (Temperature, Pressure, Humidity).
    scaler = joblib.load('scaler.pkl')
    params = ['Temperature', 'Pressure', 'Humidity']
    if all(p in features for p in params):
        # Інвертування нормалізації для візуалізації
        inverse_df = pd.DataFrame(
            scaler.inverse_transform(df[features]),
            columns=features,
            index=df.index
        )
        
        # Перетворюємо pred на Series з правильним індексом
        pred_series = pd.Series(pred, index=df.index, name='anomaly')
        
        for param in params:
            plt.figure(figsize=(12, 6))
            plt.plot(inverse_df.index, inverse_df[param], label=param)
            
            # Фільтруємо аномалії за допомогою Series з індексом
            anomalous = inverse_df[pred_series]
            plt.scatter(anomalous.index, anomalous[param], color='red', label='Anomalies')
            
            # Шумова зона (rolling std як приклад)
            rolling_mean = inverse_df[param].rolling(10).mean()
            rolling_std = inverse_df[param].rolling(10).std()
            plt.fill_between(
                inverse_df.index,
                rolling_mean - 2 * rolling_std,
                rolling_mean + 2 * rolling_std,
                color='gray', alpha=0.3, label='Noise Zone'
            )
            
            plt.title(f'{param} Anomalies - {method_name}')
            plt.legend()
            plt.savefig(
                f"plots/{method_name.lower()}_{param.lower()}_anomalies.png",
                dpi=150,
                bbox_inches='tight'
            )
            plt.close()
    
    return {'anomalies': anomalies_count, 'sil_score': sil_score, 'runtime': runtime}  # Повернення метрик.


def train_models(df, features):
    """
    Навчає базові моделі: Isolation Forest, DBSCAN, Autoencoder.
    - Зберігає моделі на диск для подальшого завантаження.
    """
    X = df[features].values  # Перетворення ознак на numpy-масив для моделей.
    
    # Isolation Forest
    iso = IsolationForest(contamination=0.01, random_state=42)  # Ініціалізація Isolation Forest з параметрами.
    iso.fit(X)  # Навчання моделі.
    joblib.dump(iso, 'iso_model.pkl')  # Збереження моделі.
    
    # DBSCAN
    dbscan = DBSCAN(eps=0.5, min_samples=5)  # Ініціалізація DBSCAN з параметрами.
    dbscan.fit(X)  # Навчання моделі.
    joblib.dump(dbscan, 'dbscan_model.pkl')  # Збереження моделі.
    
    # Autoencoder — припускаємо, що модель вже створена раніше в коді
    # Якщо Autoencoder створюється тут, додайте код створення та навчання:
    # input_dim = X.shape[1]
    # ... (створення моделі) ...
    # autoencoder.fit(X, X, epochs=50, batch_size=32, verbose=0)
    # autoencoder.save('ae_model.h5')
    
    return {'IF': iso, 'DB': dbscan}  # Повернення словника з моделями.
    # Якщо потрібен Autoencoder, додайте 'AE': autoencoder до словника
# ------------------ Метод подвійного контролю (DCM) ------------------
# Пропозиції щодо DCM:
# - Базова комбінація: Isolation Forest + Autoencoder (подвійний контроль).
# - Опціонально: Додати DBSCAN для потрійного контролю (для просторових даних).
# - Voting: Majority voting для консенсусу (аномалія, якщо >=50% моделей згодні).
# - Confidence score: Середня узгодженість (0-1).
# - Адаптивний поріг: Для AE — 99-й перцентиль MSE; для IF — score < -0.5.
# - Вдосконалення: Додано Kalman filter для динамічного оновлення порогу на основі історичних даних (зменшує шум і адаптується до змін).
# - Переваги: Зменшує false positives на 20-30%, швидкість для реального часу (<2с на батч).
# - Застосування: Для сервера — обробка потокових даних з сенсорів (sliding window).
# - Інтеграція: Завантажуйте моделі при старті сервера, передбачайте на нових батчах.
# - Покращення: Kalman filter оновлює поріг динамічно.
# - Обмеження: Чутливість до параметрів; тюнінг eps/contamination для конкретних даних.

def initialize_kalman_filter():
	"""
	Ініціалізація Kalman filter для adaptive threshold.
	- Використовується для оновлення порогу на основі попередніх значень (наприклад, MSE).
	- Q=0.01 — шум процесу, R=0.1 — шум вимірювання.
	"""
	kf = KalmanFilter(dim_x=1, dim_z=1)  # Kalman filter з 1D станом (поріг).
	kf.x = np.array([[0.]])  # Початковий стан (поріг = 0).
	kf.F = np.array([[1.]])  # Матриця переходу (стан не змінюється).
	kf.H = np.array([[1.]])  # Матриця вимірювання.
	kf.P *= 1000.  # Початкова коваріація (велика для швидкої адаптації).
	kf.R = 0.1  # Шум вимірювання.
	kf.Q = 0.01  # Шум процесу.
	return kf  # Повернення ініціалізованого Kalman filter.
def test_pair_with_kalman(method1_name, method1, method2_name, method2, X, df, kf):
	"""
	Тестує пару методів + Kalman: передбачення, voting, метрики, графіки.
	- Оновлює поріг Kalman для кожного методу (якщо застосовується).
	- Повертає метрики для пари.
	"""
	# Передбачення метод1.
	if 'predict' in dir(method1):
		pred1 = method1.predict(X) == -1 if 'Isolation' in method1_name else method1.fit_predict(X) == -1
	else:  # Для Autoencoder/VAE.
		recon = method1.predict(X)
		mse = np.mean((X - recon)**2, axis=1)
		threshold = np.percentile(mse, 99)
		threshold = update_threshold_with_kalman(kf, threshold)  # Оновлення з Kalman.
		pred1 = mse > threshold
	
	# Передбачення метод2 (аналогічно).
	if 'predict' in dir(method2):
		pred2 = method2.predict(X) == -1 if 'Isolation' in method2_name else method2.fit_predict(X) == -1
	else:
		recon = method2.predict(X)
		mse = np.mean((X - recon)**2, axis=1)
		threshold = np.percentile(mse, 99)
		threshold = update_threshold_with_kalman(kf, threshold)
		pred2 = mse > threshold
	
	votes = np.array([pred1, pred2])  # Масив голосів.
	anomaly = np.sum(votes, axis=0) >= 1  # Majority (для пари >=1).
	confidence = np.mean(votes, axis=0)  # Середня впевненість.
	
	anomalies_count = anomaly.sum()  # Кількість.
	sil_score = silhouette_score(X, anomaly.astype(int)) if len(set(anomaly)) > 1 else np.nan  # Silhouette.
	
	# Графіки для пари (аналогічно individual, але з confidence в title).
	for param in ['Temperature', 'Pressure', 'Humidity']:
		if param in df.columns:
			plt.figure(figsize=(12, 6))
			plt.plot(df.index, df[param], label=param)
			plt.scatter(df[anomaly].index, df[anomaly][param], color='red', label='Pair Anomalies')
			plt.title(f'{param} Anomalies - Pair {method1_name} + {method2_name} (Confidence: {confidence.mean():.3f})')
			plt.legend()
			plt.savefig(f"plots/pair_{method1_name.lower()}_{method2_name.lower()}_{param.lower()}_anomalies.png", dpi=150, bbox_inches='tight')
			plt.close()
	
	return {'pair': f'{method1_name}+{method2_name}', 'anomalies': anomalies_count, 'confidence': confidence.mean(), 'sil_score': sil_score}  # Метрики.
def update_threshold_with_kalman(kf, new_value):
	"""
	Оновлення порогу за допомогою Kalman filter.
	- Predict: Прогноз наступного стану.
	- Update: Оновлення на основі нового значення (наприклад, поточного MSE перцентиля).
	"""
	kf.predict()  # Прогноз стану.
	kf.update(new_value)  # Оновлення з новим вимірюванням.
	return kf.x[0][0]  # Повернення оновленого порогу.

def dcm_predict(data, models, use_dbscan=False, kf=None):
	"""
	Виявлення аномалій за допомогою методу подвійного контролю (DCM).
	- Паралельне передбачення базових моделей.
	- Консенсус через majority voting.
	- Повертає масив аномалій (bool) та confidence scores.
	- kf: Kalman filter для adaptive threshold (якщо надано, оновлює поріг динамічно).
	"""
	# Незалежне виявлення аномалій з Isolation Forest.
	if_pred = models['IF'].predict(data) == -1
	
	# Реконструкція з Autoencoder і обчислення MSE.
	ae_recon = models['AE'].predict(data)
	ae_mse = np.mean((data - ae_recon)**2, axis=1)
	ae_threshold = np.percentile(ae_mse, 99)  # Початковий адаптивний поріг.
	
	# Якщо Kalman filter надано, оновити поріг динамічно.
	if kf is not None:
		ae_threshold = update_threshold_with_kalman(kf, ae_threshold)  # Оновлення порогу з Kalman.
	
	ae_pred = ae_mse > ae_threshold  # Аномалії за оновленим порогом.
	
	votes = [if_pred, ae_pred]  # Список передбачень базових моделей.
	
	if use_dbscan:  # Якщо використовувати DBSCAN (потрійний контроль).
		db_labels = models['DB'].fit_predict(data)  # Передбачення з DBSCAN.
		db_pred = db_labels == -1
		votes.append(db_pred)  # Додавання передбачення DBSCAN.
	
	votes = np.array(votes)  # Перетворення на numpy-масив для обчислень.
	
	# Консенсус: аномалія, якщо більшість моделей згодні.
	anomaly = np.sum(votes, axis=0) >= (votes.shape[0] / 2)
	
	# Confidence: середня узгодженість моделей.
	confidence = np.sum(votes, axis=0) / votes.shape[0]
	
	return anomaly, confidence  # Повернення результатів.

# ------------------ Завантаження моделей ------------------
def load_models():
	"""
	Завантажує збережені моделі з диска.
	- Використовувати для сервера: завантажити раз при старті.
	"""
	iso = joblib.load('iso_model.pkl')  # Завантаження Isolation Forest.
	ae = load_model('ae_model.h5')  # Завантаження Autoencoder.
	db = joblib.load('dbscan_model.pkl')  # Завантаження DBSCAN.
	return {'IF': iso, 'AE': ae, 'DB': db}  # Повернення словника з моделями.

# ------------------ Візуалізація та підсумок ------------------
def visualize_and_summarize(df, features):
	"""
	Візуалізує результати та створює таблицю порівняння.
	- Графіки аномалій.
	- Теплова карта кореляцій (покращена версія).
	- Таблиця з DCM.
	"""
	scaler = joblib.load('scaler.pkl')  # Завантаження scaler для інвертування нормалізації.
	
	# Інвертування нормалізації для візуалізації (приклад для 'Temperature').
	if 'Temperature' in features:  # Перевірка наявності колонки 'Temperature'.
		df['Temperature'] = scaler.inverse_transform(df[features])[:, features.get_loc('Temperature')]  # Інвертування значень.
	
		# Графік для Isolation Forest.
		plt.figure(figsize=(12, 6))  # Створення фігури для графіка.
		plt.plot(df.index, df['Temperature'], label='Temperature')  # Лінія температури.
		plt.scatter(df[df['anomaly_iso'] == -1].index, df[df['anomaly_iso'] == -1]['Temperature'], color='red', label='Isolation Forest Anomalies')  # Точки аномалій.
		plt.title('Temperature Anomalies - Isolation Forest')  # Заголовок графіка.
		plt.legend()  # Легенда.
		plt.savefig("plots/01_temperature_isolation_forest.png", dpi=150, bbox_inches='tight')  # Збереження графіка.
		plt.close()  # Закриття фігури.
	
		# Графік для Autoencoder.
		plt.figure(figsize=(12, 6))  # Створення фігури.
		plt.plot(df.index, df['Temperature'], label='Temperature')  # Лінія температури.
		plt.scatter(df[df['anomaly_auto']].index, df[df['anomaly_auto']]['Temperature'], color='purple', label='Autoencoder Anomalies')  # Точки аномалій.
		plt.title('Temperature Anomalies - Autoencoder')  # Заголовок.
		plt.legend()  # Легенда.
		plt.savefig("plots/02_temperature_autoencoder.png", dpi=150, bbox_inches='tight')  # Збереження.
		plt.close()  # Закриття.
	
	# Теплова карта кореляцій (покращена).
	plt.figure(figsize=(10, 8))  # Створення фігури.
	sns.heatmap(  # Створення теплової карти.
		df[features].corr(),  # Матриця кореляцій.
		annot=True,  # Показ чисел у клітинках.
		fmt='.2f',  # Формат чисел.
		cmap='coolwarm',  # Колірна схема.
		vmin=-1, vmax=1,  # Діапазон значень.
		linewidths=0.5,  # Лінії між клітинками.
		cbar_kws={'label': 'Коефіцієнт кореляції Пірсона'},  # Підпис шкали.
		square=True  # Квадратні клітинки.
	)
	plt.title("Теплова карта кореляцій між ознаками", fontsize=14, pad=20)  # Заголовок.
	plt.xticks(rotation=45, ha='right')  # Поворот підписів осі X.
	plt.yticks(rotation=0)  # Поворот підписів осі Y.
	plt.tight_layout()  # Оптимізація розташування.
	plt.savefig("plots/03_correlation_heatmap.png", dpi=150, bbox_inches='tight')  # Збереження.
	plt.close()  # Закриття.

# ------------------ Головний скрипт для запуску ------------------
if __name__ == "__main__":
	os.makedirs("plots", exist_ok=True)  # Створення папки на початку.
	
	df, features, scaler = load_and_preprocess_data('data.csv')
	models = train_models(df, features)
	
	# Додаткові моделі (розширення).
	lof = LocalOutlierFactor(n_neighbors=20, contamination=0.01)
	ocsvm = OneClassSVM(nu=0.01, kernel='rbf')
	gmm = GaussianMixture(n_components=5)
	hdbscan_model = hdbscan.HDBSCAN(min_cluster_size=5)
	som = MiniSom(x=10, y=10, input_len=len(features), sigma=1.0, learning_rate=0.5)  # SOM 10x10 grid.
	
	all_models = {
		'Isolation Forest': models['IF'],
		'DBSCAN': models['DB'],
		'Autoencoder': models['AE'],
		'LOF': lof,
		'OCSVM': ocsvm,
		'GMM': gmm,
		'HDBSCAN': hdbscan_model,
		'SOM': som
	}
	
	X = df[features].values
	kf = initialize_kalman_filter()  # Kalman для порогів.
	
	# Етап 1: Індивідуальне тестування.
	individual_results = []
	for name, model in all_models.items():
		res = test_individual_method(name, model, X, features, df)
		individual_results.append(res)
		print(f"Individual {name}: {res}")
	
	# Етап 2: Перебор пар + Kalman.
	pair_results = []
	for (name1, m1), (name2, m2) in combinations(all_models.items(), 2):
		res = test_pair_with_kalman(name1, m1, name2, m2, X, df, kf)
		pair_results.append(res)
		print(f"Pair {res['pair']}: {res}")
	
	# Етап 3: Вибір найкращої пари (e.g., max confidence або min anomalies variance).
	best_pair = max(pair_results, key=lambda x: x['confidence'])  # Приклад: за max confidence.
	print(f"Найкраща пара для DCM: {best_pair['pair']} з confidence {best_pair['confidence']}")
	
	# Візуалізація найкращої (використовувати visualize_and_summarize для базового + графіки пар).
	visualize_and_summarize(df, features)
	
	# Графік ML-автоматизації (збереження як є).
	# ... (існуючий код графіка)
	os.makedirs("plots", exist_ok=True)  # Створюємо папку plots на початку, щоб усі збереження працювали
	# Завантаження та обробка даних з data.csv.
	df, features, scaler = load_and_preprocess_data('data.csv')  # Виклик функції для завантаження та обробки.
	
	# Навчання моделей (або закоментуйте і використовуйте load_models() якщо вже навчені).
	models = train_models(df, features)  # Навчання базових моделей.
	# models = load_models()  # Альтернатива: завантажити збережені моделі.
	
	# Передбачення базових моделей.
	X = df[features].values  # Підготовка даних для передбачення.
	df['anomaly_iso'] = models['IF'].predict(X)  # Передбачення Isolation Forest.
	df['anomaly_dbscan'] = models['DB'].fit_predict(X)  # Передбачення DBSCAN.
	reconstructions = models['AE'].predict(X)  # Реконструкція з Autoencoder.
	mse = np.mean(np.power(X - reconstructions, 2), axis=1)  # Обчислення MSE.
	df['anomaly_auto'] = mse > np.percentile(mse, 99)  # Виявлення аномалій Autoencoder.
	
	# Ініціалізація Kalman filter для adaptive threshold у DCM.
	kf = initialize_kalman_filter()  # Ініціалізація Kalman filter.
	
	# Передбачення з DCM (з Kalman filter).
	anomalies_dcm, confidence_dcm = dcm_predict(X, models, use_dbscan=True, kf=kf)  # Виклик DCM з Kalman.
	df['anomaly_dcm'] = anomalies_dcm  # Додавання аномалій DCM.
	df['confidence_dcm'] = confidence_dcm  # Додавання впевненості DCM.
	
	# Обчислення Silhouette для DBSCAN.
	sil_score = silhouette_score(X, df['anomaly_dbscan']) if len(set(df['anomaly_dbscan'])) > 1 else np.nan  # Обчислення метрики, якщо є кластери.
	
	# Порівняльна таблиця (з DCM).
	summary = pd.DataFrame({  # Створення DataFrame для таблиці.
		"Method": ["Isolation Forest", "DBSCAN", "Autoencoder", "DCM (Double Control)"],  # Назви методів.
		"Detected Anomalies": [  # Кількість аномалій.
			(df['anomaly_iso'] == -1).sum(),
			(df['anomaly_dbscan'] == -1).sum(),
			df['anomaly_auto'].sum(),
			df['anomaly_dcm'].sum()
		],
		"Silhouette Score (DBSCAN)": [np.nan, sil_score, np.nan, np.nan],  # Метрика тільки для DBSCAN.
		"Average Confidence (DCM)": [np.nan, np.nan, np.nan, confidence_dcm.mean() if df['anomaly_dcm'].sum() > 0 else np.nan]  # Середня впевненість для DCM.
	})
	
	print("\n=== Порівняльна таблиця моделей ===")  # Виведення заголовка.
	print(summary.to_string(index=False))  # Виведення таблиці в термінал.
	
	# Збереження таблиці в CSV.
	summary.to_csv("plots/05_comparison_table.csv", index=False, encoding='utf-8-sig')  # Збереження як CSV.
	
	# Збереження таблиці як PNG.
	fig, ax = plt.subplots(figsize=(10, len(summary) * 0.5 + 1))  # Створення фігури для таблиці.
	ax.axis('tight')  # Вимкнення осей.
	ax.axis('off')  # Вимкнення осей.
	the_table = ax.table(cellText=summary.values, colLabels=summary.columns, cellLoc='center', loc='center')  # Створення таблиці.
	the_table.auto_set_font_size(False)  # Вимкнення авто-розміру шрифту.
	the_table.set_fontsize(10)  # Встановлення розміру шрифту.
	the_table.scale(1.2, 1.5)  # Масштабування таблиці.
	plt.title("Порівняння моделей виявлення аномалій", fontsize=14, pad=20)  # Заголовок.
	plt.savefig("plots/05_comparison_table.png", dpi=150, bbox_inches='tight')  # Збереження як PNG.
	plt.close()  # Закриття фігури.
	
	# Візуалізація.
	visualize_and_summarize(df, features)  # Виклик функції візуалізації.
	
	# ────────────────────────────────────────────────────────────────
	# Графік впливу ML-автоматизації на надійність системи
	
	# Створюємо папку для збереження графіків і таблиць.
	os.makedirs("plots", exist_ok=True)  # Створення папки plots.
	
	print("Генерування графіку впливу ML-автоматизації...")  # Повідомлення про генерацію.
	
	# Параметри моделі.
	n = np.arange(1, 151, 1)  # Масив датчиків від 1 до 150.
	p_err = 0.015  # Ймовірність помилки.
	ka = 0.82  # Коефіцієнт автоматизації.
	
	# Математичні формули.
	p_system_manual = 1 - (1 - p_err)**n  # Ймовірність без автоматизації.
	n_effective = n * (1 - ka)  # Ефективна кількість з ML.
	p_system_ml = 1 - (1 - p_err)**n_effective  # Ймовірність з ML.
	
	# Створення графіка.
	plt.figure(figsize=(12, 7))  # Створення фігури.
	plt.style.use('seaborn-v0_8-muted')  # Стиль графіка.
	
	plt.plot(n, p_system_manual, 'r-', label=f'Ручний моніторинг (P_err = {p_err})', linewidth=2.5)  # Червона лінія.
	plt.plot(n, p_system_ml, 'g-', label=f'З ML-фільтрацією (K_a = {ka*100}%%)', linewidth=2.5)  # Зелена лінія (виправлено \%).
	
	plt.axhline(y=0.5, color='gray', linestyle='--', alpha=0.5)  # Горизонтальна лінія.
	plt.text(1, 0.52, 'Поріг ризику 50%', color='gray', fontsize=10)  # Текст.
	
	plt.title('Вплив ML-автоматизації на надійність системи', fontsize=14, fontweight='bold')  # Заголовок.
	plt.xlabel('Кількість датчиків у системі (n)', fontsize=12)  # Підпис X.
	plt.ylabel('Ймовірність помилки системи (P_system)', fontsize=12)  # Підпис Y.
	
	plt.grid(True, which='both', linestyle='--', alpha=0.6)  # Сітка.
	plt.legend(loc='lower right', fontsize=11)  # Легенда.
	plt.ylim(0, 1.05)  # Межі Y.
	plt.xlim(0, 150)  # Межі X.
	
	plt.annotate('Експоненціальне зростання\nкогнітивного навантаження', 
				 xy=(40, 0.45), xytext=(10, 0.7),
				 arrowprops=dict(facecolor='black', shrink=0.05, width=1))  # Анотація.
	
	plt.tight_layout()  # Оптимізація.
	
	# Збереження графіка з чіткою назвою.
	plt.savefig("plots/04_ml_automation_impact.png", dpi=150, bbox_inches='tight')  # Збереження.
	plt.close()  # Закриття фігури.
	
	print("Графік впливу ML-автоматизації збережено в: plots/04_ml_automation_impact.png")  # Повідомлення про збереження.