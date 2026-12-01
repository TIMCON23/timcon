# Імпорт бібліотеки numpy для математичних операцій з масивами.
import numpy as np

# Імпорт бібліотеки pandas для роботи з табличними даними.
import pandas as pd

# Імпорт torch для глибокого навчання, зокрема для моделі Autoencoder.
import torch

# Імпорт модулю nn з torch для створення нейронних мереж.
import torch.nn as nn

# Імпорт модулю optim з torch для оптимізації (градієнтний спуск).
import torch.optim as optim

# Імпорт DataLoader та TensorDataset з torch.utils.data для завантаження даних у батчі.
from torch.utils.data import DataLoader, TensorDataset

# Імпорт matplotlib.pyplot для створення графіків та візуалізацій.
from scipy.spatial.distance import cdist
import matplotlib.pyplot as plt
import networkx as nx
from minisom import MiniSom


# Додаємо функцію для обчислення ROC-кривої та AUC вручну (без sklearn)
def compute_roc_curve(y_true, y_scores):
    """
    Обчислює точки ROC-кривої та AUC вручну.
    y_true - справжні мітки (0/1)
    y_scores - оцінки аномальності (чим вище, тим більше ймовірність аномалії)
    Повертає: fpr, tpr, thresholds, auc
    """
    # Сортуємо за спаданням оцінки аномальності
    desc_score_indices = np.argsort(y_scores)[::-1]
    y_true = y_true[desc_score_indices]
    y_scores = y_scores[desc_score_indices]

    # Унікальні пороги (додаємо 0 і 1 для повноти)
    distinct_value_indices = np.where(np.diff(y_scores))[0]
    threshold_idxs = np.r_[distinct_value_indices, y_true.size - 1]

    # Обчислюємо кількість позитивних та негативних прикладів
    tps = np.cumsum(y_true)[threshold_idxs]
    fps = 1 + threshold_idxs - tps

    # Загальна кількість позитивних та негативних
    n_pos = np.sum(y_true)
    n_neg = len(y_true) - n_pos

    # Якщо немає позитивних або негативних — повертаємо порожні криві
    if n_pos == 0 or n_neg == 0:
        return np.array([0, 1]), np.array([0, 1]), np.array([0, 1]), 0.5

    # Обчислюємо FPR та TPR
    fpr = fps / n_neg
    tpr = tps / n_pos

    # Додаємо точку (0,0) на початку та (1,1) в кінці
    fpr = np.r_[0, fpr]
    tpr = np.r_[0, tpr]

    # Обчислення AUC методом трапецій
    auc = np.trapz(tpr, fpr)

    # Повертаємо fpr, tpr, пороги та AUC
    thresholds = y_scores[threshold_idxs]
    return fpr, tpr, thresholds, auc


# Визначення функції для обчислення метрик класифікації (precision, recall, F1-score).
def calculate_metrics(y_true, y_pred):
    tp = np.sum((y_true == 1) & (y_pred == 1))
    fp = np.sum((y_true == 0) & (y_pred == 1))
    fn = np.sum((y_true == 1) & (y_pred == 0))
    tn = np.sum((y_true == 0) & (y_pred == 0))

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = (
        2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
    )

    return {"precision": precision, "recall": recall, "f1": f1}


# Проста реалізація Kalman-фільтра.
class SimpleKalman:
    def __init__(
        self, process_variance=0.01, measurement_variance=0.1, estimated_variance=1000.0
    ):
        self.x = 0.0
        self.P = estimated_variance
        self.Q = process_variance
        self.R = measurement_variance

    def predict(self):
        self.P += self.Q
        return self.x

    def update(self, measurement):
        K = self.P / (self.P + self.R)
        self.x += K * (measurement - self.x)
        self.P = (1 - K) * self.P
        return self.x


# Генерація синтетичних даних з аномаліями та дрейфом.
def generate_synthetic_data(
    n_samples=2000, n_features=3, anomaly_ratio=0.05, drift=True
):
    np.random.seed(42)
    X_normal = np.random.normal(
        0, 1, size=(int(n_samples * (1 - anomaly_ratio)), n_features)
    )
    X_anomalies = np.random.uniform(
        -10, 10, size=(int(n_samples * anomaly_ratio), n_features)
    )
    X = np.vstack([X_normal, X_anomalies])
    y = np.array([0] * len(X_normal) + [1] * len(X_anomalies))

    if drift:
        time_factor = np.linspace(0, 1, n_samples)
        X += time_factor[:, np.newaxis] * np.random.normal(0, 2, size=X.shape)

    indices = np.random.permutation(n_samples)
    X = X[indices]
    y = y[indices]

    df = pd.DataFrame(X, columns=[f"Feature_{i}" for i in range(n_features)])
    df["DateTime"] = pd.date_range(start="2023-01-01", periods=n_samples, freq="T")
    df.set_index("DateTime", inplace=True)

    return df, [f"Feature_{i}" for i in range(n_features)], y


# Ручний StandardScaler.
class StandardScalerManual:
    def __init__(self):
        self.mean_ = None
        self.std_ = None

    def fit_transform(self, X):
        self.mean_ = np.mean(X, axis=0)
        self.std_ = np.std(X, axis=0) + 1e-8
        return (X - self.mean_) / self.std_

    def inverse_transform(self, X):
        return X * self.std_ + self.mean_


# Модель Autoencoder.
class Autoencoder(nn.Module):
    def __init__(self, input_dim):
        super(Autoencoder, self).__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 32),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(32, 16),
            nn.ReLU(),
        )
        self.decoder = nn.Sequential(
            nn.Linear(16, 32), nn.ReLU(), nn.Linear(32, input_dim), nn.Sigmoid()
        )

    def forward(self, x):
        encoded = self.encoder(x)
        decoded = self.decoder(encoded)
        return decoded


# Навчання Autoencoder.
def train_autoencoder(X, epochs=50, batch_size=32, lr=0.001):
    device = torch.device("cpu")
    model = Autoencoder(X.shape[1]).to(device)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    dataset = TensorDataset(torch.FloatTensor(X))
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    for epoch in range(epochs):
        for data in loader:
            inputs = data[0].to(device)
            outputs = model(inputs)
            loss = criterion(outputs, inputs)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    return model


# Євклідові відстані для виявлення аномалій.
def euclidean_outliers(X, threshold_percentile=95):
    mean = np.mean(X, axis=0)
    dist = np.linalg.norm(X - mean, axis=1)
    threshold = np.percentile(dist, threshold_percentile)
    return dist > threshold, dist  # Повертаємо також оцінки для ROC


# Просте виявлення за кількістю сусідів.
def simple_distance_outliers(X, eps=2.0, min_samples=5):
    dists = cdist(X, X)
    neighbors = np.sum(dists < eps, axis=1) - 1
    return neighbors < min_samples, -neighbors  # Негативна кількість сусідів як оцінка


# DCM з історією порогів та оцінками для ROC.
def dcm_predict_with_history(X, ae_model, y_true, kf=None, use_distance=True):
    ae_recon = ae_model(torch.FloatTensor(X)).detach().numpy()
    ae_mse = np.mean((X - ae_recon) ** 2, axis=1)

    thresholds_history = []
    current_threshold = np.percentile(ae_mse, 95)

    if kf is not None:
        for mse_val in ae_mse:
            kf.predict()
            new_thresh = kf.update(current_threshold)
            thresholds_history.append(new_thresh)
            current_threshold = new_thresh
        ae_threshold = (
            thresholds_history[-1] if thresholds_history else current_threshold
        )
    else:
        ae_threshold = current_threshold
        thresholds_history = [ae_threshold] * len(ae_mse)

    ae_pred = ae_mse > ae_threshold

    eucl_pred, eucl_scores = euclidean_outliers(X)

    votes = [ae_pred, eucl_pred]
    anomaly_scores = ae_mse + eucl_scores  # Комбінована оцінка для ROC

    if use_distance:
        dist_pred, dist_scores = simple_distance_outliers(X)
        votes.append(dist_pred)
        anomaly_scores += dist_scores  # Додаємо негативну оцінку сусідів

    votes = np.array(votes)
    anomaly = (np.sum(votes, axis=0) >= (votes.shape[0] / 2)).astype(int)

    metrics = calculate_metrics(y_true, anomaly)

    # Обчислення ROC-кривої на основі комбінованої оцінки
    fpr, tpr, thresholds, auc = compute_roc_curve(y_true, anomaly_scores)

    return anomaly, metrics, thresholds_history, ae_mse, fpr, tpr, auc


# Просте передбачення ансамблю (без Kalman).
def simple_ensemble_predict(X, ae_model, y_true, use_distance=True):
    ae_recon = ae_model(torch.FloatTensor(X)).detach().numpy()
    ae_mse = np.mean((X - ae_recon) ** 2, axis=1)
    ae_threshold = np.percentile(ae_mse, 95)
    ae_pred = ae_mse > ae_threshold

    eucl_pred, eucl_scores = euclidean_outliers(X)

    votes = [ae_pred, eucl_pred]
    anomaly_scores = ae_mse + eucl_scores

    if use_distance:
        dist_pred, dist_scores = simple_distance_outliers(X)
        votes.append(dist_pred)
        anomaly_scores += dist_scores

    votes = np.array(votes)
    anomaly = (np.sum(votes, axis=0) >= (votes.shape[0] / 2)).astype(int)

    metrics = calculate_metrics(y_true, anomaly)

    fpr, tpr, thresholds, auc = compute_roc_curve(y_true, anomaly_scores)

    return anomaly, metrics, fpr, tpr, auc


# Візуалізація згладжування фільтром Кальмана.
def visualize_kalman_smoothing(data_series, kf_instance):
    """
    Застосовує фільтр Кальмана до часового ряду та візуалізує результат і 'шум'.
    """
    smoothed_data = []
    # Скидаємо стан фільтра для чесного експерименту
    kf_instance.x = data_series[0]
    kf_instance.P = 1000.0

    for x in data_series:
        kf_instance.predict()
        smoothed_data.append(kf_instance.update(x))

    smoothed_data = np.array(smoothed_data)
    noise = data_series - smoothed_data

    plt.figure(figsize=(14, 8))

    plt.subplot(2, 1, 1)
    plt.plot(data_series, label="Сирі дані (з шумом)", color="lightgray", alpha=0.8)
    plt.plot(smoothed_data, label="Згладжені дані (Kalman)", color="blue", linewidth=2)
    plt.title("Фільтр Кальмана: Згладжування сигналу", fontsize=14)
    plt.legend()
    plt.grid(True, alpha=0.3)

    plt.subplot(2, 1, 2)
    plt.plot(noise, label="Виділений шум (Raw - Smoothed)", color="orange", alpha=0.7)
    plt.hlines(0, 0, len(noise), colors="black", linestyles="--")
    plt.title("Залишкова різниця (Шум)", fontsize=14)
    plt.legend()
    plt.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("plots/11_kalman_smoothing_noise.png", dpi=150)
    plt.close()
    print("Збережено: plots/11_kalman_smoothing_noise.png")


# Навчання та візуалізація карти Кохонена (SOM).
def train_and_visualize_som(X, x_dim=10, y_dim=10, sigma=1.0, learning_rate=0.5):
    """
    Навчає SOM та будує U-Matrix (матрицю відстаней) і точки даних на ній.
    """
    from minisom import MiniSom  # Ensure import if not global (added global previously)

    # Ініціалізація та навчання
    som = MiniSom(x_dim, y_dim, X.shape[1], sigma=sigma, learning_rate=learning_rate)
    som.random_weights_init(X)
    som.train_random(X, 1000)  # 1000 ітерацій

    plt.figure(figsize=(10, 8))
    # Відображення U-Matrix (відстані між нейронами)
    plt.pcolor(som.distance_map().T, cmap="bone_r")
    plt.colorbar(label="Відстань (схожість)")

    # Накладання даних (крапкові діаграми)
    # Ми можемо додати невеликий "jitter" (шум) до координат, щоб точки не зливалися
    for i, x in enumerate(X):
        w = som.winner(x)
        # Координати центру + випадкове зміщення
        plt.plot(
            w[0] + 0.5 + np.random.randn() / 20,
            w[1] + 0.5 + np.random.randn() / 20,
            "o",
            markerfacecolor="None",
            markeredgecolor="red",
            markersize=5,
            markeredgewidth=1,
            alpha=0.6,
        )

    plt.title("Карта Кохонена (SOM): Кластери та розподіл даних", fontsize=14)
    plt.tight_layout()
    plt.savefig("plots/12_kohonen_som_clusters.png", dpi=150)
    plt.close()
    print("Збережено: plots/12_kohonen_som_clusters.png")


# Візуалізація топології агентів.
def visualize_agent_topology(n_agents=7):
    """
    Створює та візуалізує граф зв'язків між агентами.
    """
    G = nx.Graph()
    # Створюємо агентів
    agents = [f"Agent_{i+1}" for i in range(n_agents)]
    G.add_nodes_from(agents)

    # Випадкові зв'язки (імітуємо топологію мережі)
    np.random.seed(42)
    for i in range(n_agents):
        for j in range(i + 1, n_agents):
            if np.random.rand() > 0.6:  # 40% ймовірність зв'язку
                weight = np.random.randint(1, 10)
                G.add_edge(agents[i], agents[j], weight=weight)

    # Гарантуємо, що граф зв'язний (для краси)
    if not nx.is_connected(G):
        # Додаємо кільцеві зв'язки, якщо треба
        for i in range(n_agents - 1):
            G.add_edge(agents[i], agents[i + 1])

    pos = nx.spring_layout(G, seed=42)  # Розміщення вузлів

    plt.figure(figsize=(10, 8))
    # Вузли
    nx.draw_networkx_nodes(
        G, pos, node_size=2000, node_color="lightblue", edgecolors="black"
    )
    # Мітки вузлів
    nx.draw_networkx_labels(G, pos, font_size=12, font_weight="bold")
    # Ребра
    nx.draw_networkx_edges(G, pos, width=2, alpha=0.6, edge_color="gray")
    # Ваги ребер (опціонально)
    edge_labels = nx.get_edge_attributes(G, "weight")
    nx.draw_networkx_edge_labels(G, pos, edge_labels=edge_labels)

    plt.title(f"Топологічна мапа агентів системи ({n_agents} вузлів)", fontsize=14)
    plt.axis("off")
    plt.tight_layout()
    plt.savefig("plots/13_agent_topology_graph.png", dpi=150)
    plt.close()
    print("Збережено: plots/13_agent_topology_graph.png")


# Головний блок виконання.
if __name__ == "__main__":
    # Створюємо папку для графіків.
    import os

    os.makedirs("plots", exist_ok=True)

    # Генерація синтетичних даних.
    df, features, y_true = generate_synthetic_data(n_samples=500)

    # Нормалізація.
    scaler = StandardScalerManual()
    X_scaled = scaler.fit_transform(df[features].values)

    # Навчання Autoencoder.
    ae_model = train_autoencoder(X_scaled, epochs=20)

    # Ініціалізація Kalman.
    kf = SimpleKalman()

    # Передбачення DCM.
    (
        anomalies_dcm,
        metrics_dcm,
        thresh_history,
        mse_values,
        fpr_dcm,
        tpr_dcm,
        auc_dcm,
    ) = dcm_predict_with_history(X_scaled, ae_model, y_true, kf=kf, use_distance=True)

    # Передбачення простого ансамблю.
    anomalies_ens, metrics_ens, fpr_ens, tpr_ens, auc_ens = simple_ensemble_predict(
        X_scaled, ae_model, y_true, use_distance=True
    )

    # Виведення результатів.
    print("DCM Metrics:", metrics_dcm)
    print("Simple Ensemble Metrics:", metrics_ens)
    print(f"DCM AUC: {auc_dcm:.4f}")
    print(f"Simple Ensemble AUC: {auc_ens:.4f}")

    improvement_f1 = (
        ((metrics_dcm["f1"] - metrics_ens["f1"]) / metrics_ens["f1"] * 100)
        if metrics_ens["f1"] > 0
        else 0
    )
    print(f"Improvement in F1-score: {improvement_f1:.2f}%")

    # 1. Порівняння метрик (bar chart)
    metrics_df = pd.DataFrame(
        {
            "Method": ["DCM (Double Control)", "Simple Ensemble"],
            "Precision": [metrics_dcm["precision"], metrics_ens["precision"]],
            "Recall": [metrics_dcm["recall"], metrics_ens["recall"]],
            "F1-Score": [metrics_dcm["f1"], metrics_ens["f1"]],
        }
    )

    plt.figure(figsize=(10, 6))
    metrics_df.set_index("Method")[["Precision", "Recall", "F1-Score"]].plot(
        kind="bar", rot=0, colormap="viridis"
    )
    plt.title("Порівняння метрик виявлення аномалій", fontsize=14, pad=15)
    plt.ylabel("Значення метрики", fontsize=12)
    plt.ylim(0, 1.05)
    plt.grid(axis="y", linestyle="--", alpha=0.7)
    plt.legend(title="Метрики", bbox_to_anchor=(1.02, 1), loc="upper left")
    plt.tight_layout()
    plt.savefig("plots/06_metrics_bar_comparison.png", dpi=150, bbox_inches="tight")
    plt.close()

    # 2. ROC-крива
    plt.figure(figsize=(10, 8))
    plt.plot(fpr_dcm, tpr_dcm, "b-", label=f"DCM (AUC = {auc_dcm:.3f})", linewidth=2.5)
    plt.plot(
        fpr_ens,
        tpr_ens,
        "r--",
        label=f"Simple Ensemble (AUC = {auc_ens:.3f})",
        linewidth=2.5,
    )
    plt.plot([0, 1], [0, 1], "k--", alpha=0.5)  # Діагональ випадкового класифікатора
    plt.title("ROC-крива: DCM vs Simple Ensemble", fontsize=14, pad=15)
    plt.xlabel("False Positive Rate (FPR)", fontsize=12)
    plt.ylabel("True Positive Rate (TPR) / Recall", fontsize=12)
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.grid(True, linestyle="--", alpha=0.7)
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig("plots/10_roc_curve_comparison.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("Збережено: plots/10_roc_curve_comparison.png")

    # 3. Динаміка порогу (Kalman)
    if len(thresh_history) > 0:
        plt.figure(figsize=(12, 6))
        time_axis = np.arange(len(thresh_history))
        plt.plot(
            time_axis,
            thresh_history,
            "b-",
            label="Adaptive Threshold (Kalman)",
            linewidth=2,
        )
        plt.plot(
            time_axis,
            np.percentile(mse_values, 95) * np.ones_like(time_axis),
            "r--",
            label="Static 95th percentile",
            alpha=0.6,
        )
        plt.title("Динаміка адаптивного порогу виявлення (Kalman filter)", fontsize=14)
        plt.xlabel("Індекс зразка (час)", fontsize=12)
        plt.ylabel("Значення порогу", fontsize=12)
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(
            "plots/07_adaptive_threshold_dynamics.png", dpi=150, bbox_inches="tight"
        )
        plt.close()

    # 4. Розподіл MSE
    plt.figure(figsize=(10, 6))
    plt.hist(
        mse_values,
        bins=60,
        color="skyblue",
        edgecolor="black",
        alpha=0.7,
        label="MSE реконструкції",
    )
    plt.axvline(
        x=np.percentile(mse_values, 95),
        color="red",
        linestyle="--",
        label="Static поріг (95%)",
    )
    if len(thresh_history) > 0:
        plt.axvline(
            x=thresh_history[-1],
            color="green",
            linestyle="-",
            linewidth=2.5,
            label=f"Фінальний adaptive поріг: {thresh_history[-1]:.4f}",
        )
    plt.title("Розподіл втрат реконструкції Autoencoder та пороги", fontsize=14)
    plt.xlabel("MSE (Mean Squared Error)", fontsize=12)
    plt.ylabel("Кількість зразків", fontsize=12)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(
        "plots/08_mse_distribution_thresholds.png", dpi=150, bbox_inches="tight"
    )
    plt.close()

    # 5. Часова діаграма аномалій
    plt.figure(figsize=(14, 7))
    plt.plot(df.index, df[features[0]], label=features[0], color="blue", alpha=0.7)
    plt.scatter(
        df.index[anomalies_dcm == 1],
        df[features[0]][anomalies_dcm == 1],
        color="red",
        s=60,
        label="Аномалії (DCM)",
        zorder=5,
    )
    plt.title(f"Виявлені аномалії методом DCM на ознаці {features[0]}", fontsize=14)
    plt.xlabel("Час", fontsize=12)
    plt.ylabel("Значення ознаки (після нормалізації)", fontsize=12)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("plots/09_anomalies_timeseries_dcm.png", dpi=150, bbox_inches="tight")
    plt.close()

    print("Всі базові графіки збережено в папці 'plots'")

    # --- Нові візуалізації ---
    print("\nГенерація додаткових графіків (Kalman Noise, SOM, Topology)...")

    # 6. Візуалізація шуму Kalman
    # Беремо першу ознаку для прикладу
    kf_vis = SimpleKalman(process_variance=0.01, measurement_variance=0.1)
    visualize_kalman_smoothing(X_scaled[:, 0], kf_vis)

    # 7. Карта Кохонена (SOM)
    train_and_visualize_som(X_scaled, x_dim=15, y_dim=15)

    # 8. Топологія агентів
    visualize_agent_topology(n_agents=8)

    print("Всі нові графіки створено!")
