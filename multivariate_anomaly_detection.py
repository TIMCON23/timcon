"""
Багатовимірний пошук аномалій на sensor data (Temperature, Humidity, Pressure, CO2, Relay)
Методи: Isolation Forest, Autoencoder, DBSCAN, Mahalanobis, Fractal (per-feature)
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.ensemble import IsolationForest
from sklearn.cluster import DBSCAN
from sklearn.preprocessing import StandardScaler
from scipy.spatial.distance import mahalanobis
from scipy import stats

import matplotlib

matplotlib.use("Agg")

PLOTS_DIR = "plots"
os.makedirs(PLOTS_DIR, exist_ok=True)

# =============================================
# 1. Завантаження даних
print("Завантаження data_clean.csv...")
df = pd.read_csv("data_clean.csv")
df["DateTime"] = pd.to_datetime(df["DateTime"])
df = df.sort_values("DateTime").reset_index(drop=True)

features = ["Temperature", "Humidity", "Pressure", "CO2_ppm", "Relay_Temperature"]
X = df[features].values.copy()

# CO2 має 2 NaN
nan_mask = np.isnan(X).any(axis=1)
print(f"   Рядків з NaN: {nan_mask.sum()}")
# Заповнюємо медіаною
for j in range(X.shape[1]):
    med = np.nanmedian(X[:, j])
    X[:, j] = np.where(np.isnan(X[:, j]), med, X[:, j])

t = np.arange(len(X))
print(f"✅ {len(X)} рядків, {X.shape[1]} ознак: {features}")

# 2. Масштабування
scaler = StandardScaler()
Xs = scaler.fit_transform(X)

# =============================================
# 3. Isolation Forest
print("\n🌲 Isolation Forest...")
iso = IsolationForest(n_estimators=200, contamination=0.05, random_state=42, n_jobs=-1)
iso_pred = iso.fit_predict(Xs)
iso_anom = iso_pred == -1
iso_scores = -iso.score_samples(Xs)  # чим вище, тим аномальніше
n_iso = iso_anom.sum()
print(f"   Виявлено: {n_iso} ({n_iso/len(X)*100:.1f}%)")

# =============================================
# 4. Autoencoder (багатовимірний)
print("\n🧠 Autoencoder (мультівимірний)...")


class AEMulti(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.e = nn.Sequential(
            nn.Linear(d, 32), nn.ReLU(), nn.Dropout(0.2), nn.Linear(32, 8), nn.ReLU()
        )
        self.d = nn.Sequential(nn.Linear(8, 32), nn.ReLU(), nn.Linear(32, d))

    def forward(self, x):
        return self.d(self.e(x))


xt = torch.FloatTensor(Xs)
ae = AEMulti(Xs.shape[1])
opt = optim.Adam(ae.parameters(), lr=0.001)
ld = DataLoader(TensorDataset(xt), batch_size=32, shuffle=True)

for ep in range(200):
    for (b,) in ld:
        l = nn.MSELoss()(ae(b), b)
        opt.zero_grad()
        l.backward()
        opt.step()
    if ep % 50 == 0:
        print(f"   ep {ep:3d} loss={l.item():.6f}")

ae.eval()
with torch.no_grad():
    rec = ae(xt).numpy()
ae_mse = np.mean((Xs - rec) ** 2, axis=1)
ae_sc = ae_mse / (ae_mse.max() + 1e-8)
ae_thresh = np.percentile(ae_mse, 95)
ae_anom = ae_mse > ae_thresh
n_ae = ae_anom.sum()
print(f"   Виявлено: {n_ae} ({n_ae/len(X)*100:.1f}%)")

# =============================================
# 5. DBSCAN
print("\n🔵 DBSCAN...")
eps = np.percentile(np.linalg.norm(Xs - Xs.mean(axis=0), axis=1), 90)
db = DBSCAN(eps=eps * 0.5, min_samples=5)
db_pred = db.fit_predict(Xs)
db_anom = db_pred == -1
n_db = db_anom.sum()
# DBSCAN не дає scores — використаємо відстань до центроїда
db_scores = np.linalg.norm(Xs - Xs.mean(axis=0), axis=1)
print(f"   Виявлено: {n_db} ({n_db/len(X)*100:.1f}%)")

# =============================================
# 6. Mahalanobis Distance
print("\n📐 Mahalanobis Distance...")
cov = np.cov(Xs.T) + np.eye(Xs.shape[1]) * 1e-6
cov_inv = np.linalg.inv(cov)
mean = Xs.mean(axis=0)
maha_dist = np.array([mahalanobis(x, mean, cov_inv) for x in Xs])
maha_thresh = stats.chi2.ppf(0.95, df=Xs.shape[1])
maha_anom = maha_dist > np.sqrt(maha_thresh)
n_maha = maha_anom.sum()
maha_sc = maha_dist / (maha_dist.max() + 1e-8)
print(f"   Виявлено: {n_maha} ({n_maha/len(X)*100:.1f}%)")

# =============================================
# 7. Класичний 3σ (багатовимірний — хоча б 1 ознака за межами)
print("\n📊 3σ багатовимірний...")
sigma_mask = np.abs(Xs) > 3
sigma_anom = sigma_mask.any(axis=1)
sigma_scores = np.max(np.abs(Xs), axis=1)
n_sigma = sigma_anom.sum()
print(f"   Виявлено: {n_sigma} ({n_sigma/len(X)*100:.1f}%)")

# Показуємо які ознаки вибиваються
for j, feat in enumerate(features):
    n_feat = sigma_mask[:, j].sum()
    if n_feat > 0:
        print(f"     {feat}: {n_feat} точок за 3σ")

# =============================================
# 8. Фрактальний DFA на кожній ознаці (спрощений R/S)
print("\n📏 Фрактальний R/S (по кожній ознаці)...")


def rs_hurst(series, w=50):
    H = np.full(len(series), 0.5)
    for i in range(w, len(series)):
        sub = series[i - w : i]
        N = len(sub)
        Y = np.cumsum(sub - sub.mean())
        R = Y.max() - Y.min()
        S = sub.std()
        if S > 0 and R > 0:
            H[i] = np.clip(np.log(R / S) / np.log(N), 0.1, 0.9)
    return H


fractal_per_feat = np.zeros((len(X), len(features)))
for j in range(len(features)):
    col = Xs[:, j]
    fractal_per_feat[:, j] = rs_hurst(col, w=50)

# Аномалія якщо H різко змінюється
fractal_scores = np.zeros(len(X))
for j in range(len(features)):
    h = fractal_per_feat[:, j]
    h_mean = h[50:].mean()
    h_std = h[50:].std()
    # Відхилення від середнього H
    dev = np.abs(h - h_mean) / (h_std + 1e-8)
    fractal_scores = np.maximum(fractal_scores, dev)

fractal_thresh = np.percentile(fractal_scores, 95)
fractal_anom = fractal_scores > fractal_thresh
n_frac = fractal_anom.sum()
fractal_sc = fractal_scores / (fractal_scores.max() + 1e-8)
print(f"   Виявлено: {n_frac} ({n_frac/len(X)*100:.1f}%)")

# =============================================
# 9. АНСАМБЛЬ — зважене комбінування всіх методів
print("\n" + "=" * 80)
print("📊 АНСАМБЛЬ")
print("=" * 80)


# Нормалізуємо всі scores до [0, 1]
def norm01(x):
    return (x - x.min()) / (x.max() - x.min() + 1e-8)


all_scores = {
    "Isolation Forest": norm01(iso_scores),
    "Autoencoder": norm01(ae_sc),
    "DBSCAN": norm01(db_scores),
    "Mahalanobis": norm01(maha_sc),
    "3σ multivar": norm01(sigma_scores),
    "Fractal R/S": norm01(fractal_sc),
}

# Рівні ваги
ens_equal = np.mean(list(all_scores.values()), axis=0)

# Зважені: більше ваги методам з кращою селективністю
# IF та AE зазвичай найнадійніші
ens_weighted = (
    0.25 * all_scores["Isolation Forest"]
    + 0.25 * all_scores["Autoencoder"]
    + 0.15 * all_scores["DBSCAN"]
    + 0.15 * all_scores["Mahalanobis"]
    + 0.10 * all_scores["3σ multivar"]
    + 0.10 * all_scores["Fractal R/S"]
)

results_ens = {}
for pct in [90, 92, 94, 95, 96, 98]:
    for name, sc in [("E_equal", ens_equal), ("E_weighted", ens_weighted)]:
        thr = np.percentile(sc, pct)
        idx = np.where(sc >= thr)[0]
        results_ens[f"{name} p{pct}"] = {"idx": idx, "sc": sc, "N": len(idx)}

# Вибірковий друк
print(f"{'Ансамбль':<20} {'N':>5} {'%':>6}")
print("─" * 35)
for nm, r in results_ens.items():
    print(f"  {nm:<20} {r['N']:>5} {r['N']/len(X)*100:>5.1f}%")

# Використовуємо E_weighted p95 як основний
ens_main = results_ens["E_weighted p95"]
ens_idx = ens_main["idx"]
ens_sc = ens_main["sc"]
n_ens = len(ens_idx)

print(
    f"\n   🏆 Основний ансамбль: E_weighted p95 — {n_ens} аномалій ({n_ens/len(X)*100:.1f}%)"
)

# =============================================
# 10. Аналіз: які точки виявлені якими методами
print("\n" + "=" * 80)
print("📋 ДЕТЕКЦІЯ ПО МЕТОДАХ")
print("=" * 80)

method_anoms = {
    "Isolation Forest": iso_anom,
    "Autoencoder": ae_anom,
    "DBSCAN": db_anom,
    "Mahalanobis": maha_anom,
    "3σ multivar": sigma_anom,
    "Fractal R/S": fractal_anom,
    "Ансамбль": np.array([i in ens_idx for i in range(len(X))]),
}

print(f"{'Метод':<20} {'N':>5} {'%':>6}")
print("─" * 35)
for nm, mask in method_anoms.items():
    n = mask.sum()
    print(f"  {nm:<20} {n:>5} {n/len(X)*100:>5.1f}%")

# Спільні аномалії (виявлені ≥3 методами)
vote_count = np.sum(list(method_anoms.values())[:-1], axis=0).astype(
    int
)  # без ансамблю
strong_anom = vote_count >= 3
n_strong = strong_anom.sum()
print(f"\n   Сильні аномалії (≥3 методи): {n_strong} ({n_strong/len(X)*100:.1f}%)")
print(f"   Ансамбль p95: {n_ens} ({n_ens/len(X)*100:.1f}%)")

# Перетин ансамблю та сильних
ens_set = set(ens_idx)
strong_set = set(np.where(strong_anom)[0])
overlap = len(ens_set & strong_set)
print(f"   Перетин: {overlap} точок")

# =============================================
# 11. ГРАФІКИ
fig = plt.figure(figsize=(22, 16))
gs = GridSpec(4, 2, hspace=0.35, wspace=0.3)

# --- 1. Температура + аномалії ---
ax1 = fig.add_subplot(gs[0, 0])
ax1.plot(t, X[:, 0], "steelblue", lw=0.8, alpha=0.8, label="Temperature")
for nm, mask in [
    ("Ансамбль", np.array([i in ens_idx for i in range(len(X))])),
    ("IF", iso_anom),
    ("AE", ae_anom),
]:
    idx_n = np.where(mask)[0]
    if len(idx_n) > 0:
        ax1.scatter(
            idx_n, X[idx_n, 0], s=40, zorder=5, label=f"{nm} ({len(idx_n)})", alpha=0.7
        )
ax1.set_ylabel("Temperature (°C)")
ax1.set_title("Temperature + аномалії")
ax1.legend(fontsize=7)
ax1.grid(True, alpha=0.3)

# --- 2. Humidity ---
ax2 = fig.add_subplot(gs[0, 1])
ax2.plot(t, X[:, 1], "teal", lw=0.8, alpha=0.8, label="Humidity")
idx_e = np.array([i in ens_idx for i in range(len(X))])
ax2.scatter(
    t[idx_e],
    X[idx_e, 1],
    c="red",
    s=30,
    zorder=5,
    label=f"Ансамбль ({n_ens})",
    alpha=0.7,
)
ax2.set_ylabel("Humidity (%)")
ax2.set_title("Humidity + аномалії")
ax2.legend(fontsize=7)
ax2.grid(True, alpha=0.3)

# --- 3. Pressure ---
ax3 = fig.add_subplot(gs[1, 0])
ax3.plot(t, X[:, 2], "sienna", lw=0.8, alpha=0.8, label="Pressure")
ax3.scatter(
    t[idx_e],
    X[idx_e, 2],
    c="red",
    s=30,
    zorder=5,
    label=f"Ансамбль ({n_ens})",
    alpha=0.7,
)
ax3.set_ylabel("Pressure (hPa)")
ax3.set_title("Pressure + аномалії")
ax3.legend(fontsize=7)
ax3.grid(True, alpha=0.3)

# --- 4. CO2 ---
ax4 = fig.add_subplot(gs[1, 1])
ax4.plot(t, X[:, 3], "purple", lw=0.8, alpha=0.8, label="CO2 (ppm)")
ax4.scatter(
    t[idx_e],
    X[idx_e, 3],
    c="red",
    s=30,
    zorder=5,
    label=f"Ансамбль ({n_ens})",
    alpha=0.7,
)
ax4.set_ylabel("CO2 (ppm)")
ax4.set_title("CO2 + аномалії")
ax4.legend(fontsize=7)
ax4.grid(True, alpha=0.3)

# --- 5. Кількість методів, що голосують (vote count) ---
ax5 = fig.add_subplot(gs[2, 0])
colors_vote = plt.cm.RdYlGn_r(np.linspace(0.2, 0.9, 6))
for v in range(1, 7):
    idx_v = np.where(vote_count == v)[0]
    if len(idx_v) > 0:
        ax5.scatter(
            idx_v,
            np.full(len(idx_v), v),
            c=[colors_vote[v - 1]],
            s=30,
            alpha=0.7,
            label=f"{v} метод(ів)",
        )
ax5.set_xlabel("Часовий відлік")
ax5.set_ylabel("Кількість методів")
ax5.set_title("Голосування методів (чим більше — тим сильніша аномалія)")
ax5.legend(fontsize=7, loc="upper left", framealpha=0.9)
ax5.grid(True, alpha=0.3)

# --- 6. Ансамбль score ---
ax6 = fig.add_subplot(gs[2, 1])
ax6.plot(t, ens_sc, "darkorange", lw=0.8, alpha=0.8)
ax6.fill_between(t, 0, ens_sc, alpha=0.3, color="orange")
ax6.axhline(
    y=np.percentile(ens_sc, 95), color="red", ls="--", lw=1.5, label=f"p95 поріг"
)
if n_ens > 0:
    ax6.scatter(
        t[ens_idx],
        ens_sc[ens_idx],
        c="red",
        s=40,
        zorder=5,
        alpha=0.8,
        label=f"Аномалії ({n_ens})",
    )
ax6.set_xlabel("Часовий відлік")
ax6.set_ylabel("Ансамбль score")
ax6.set_title(f"Ансамбль: E_weighted p95 ({n_ens} аномалій, {n_ens/len(X)*100:.1f}%)")
ax6.legend(fontsize=8)
ax6.grid(True, alpha=0.3)

# --- 7. Correlation heatmap ---
ax7 = fig.add_subplot(gs[3, 0])
corr = np.corrcoef(X.T)
im = ax7.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
ax7.set_xticks(range(len(features)))
ax7.set_yticks(range(len(features)))
ax7.set_xticklabels([f[:8] for f in features], rotation=45, ha="right", fontsize=8)
ax7.set_yticklabels([f[:8] for f in features], fontsize=8)
for i in range(len(features)):
    for j in range(len(features)):
        ax7.text(
            j,
            i,
            f"{corr[i,j]:.2f}",
            ha="center",
            va="center",
            fontsize=7,
            color="white" if abs(corr[i, j]) > 0.5 else "black",
        )
plt.colorbar(im, ax=ax7, fraction=0.046)
ax7.set_title("Кореляційна матриця ознак", fontweight="bold")

# --- 8. Порівняння N аномалій ---
ax8 = fig.add_subplot(gs[3, 1])
names_bar = list(method_anoms.keys())
counts_bar = [method_anoms[n].sum() for n in names_bar]
clr = ["#FF5722" if c == max(counts_bar) else "#42A5F5" for c in counts_bar]
bars = ax8.barh(
    names_bar[::-1], counts_bar[::-1], color=clr[::-1], edgecolor="gray", height=0.6
)
for b, c in zip(bars, counts_bar[::-1]):
    ax8.text(
        c + max(counts_bar) * 0.02,
        b.get_y() + b.get_height() / 2,
        str(c),
        va="center",
        fontsize=9,
        fontweight="bold",
    )
ax8.set_xlabel("Кількість виявлених точок")
ax8.set_title("Кількість аномалій по методах", fontweight="bold")
ax8.set_xlim(0, max(counts_bar) * 1.2)
ax8.grid(axis="x", alpha=0.3)

fig.suptitle(
    "Багатовимірний пошук аномалій — sensor data\n(Temperature, Humidity, Pressure, CO2, Relay)",
    fontsize=14,
    fontweight="bold",
)
op = os.path.join(PLOTS_DIR, "multivariate_anomaly_detection.png")
fig.savefig(op, dpi=300, bbox_inches="tight")
print(f"\n✅ Графік: {op}")
plt.close(fig)

# =============================================
# 12. Детальний звіт про сильні аномалії
print("\n" + "=" * 80)
print("📋 НАЙСИЛЬНІШІ АНОМАЛІЇ (виявлені ≥3 методами)")
print("=" * 80)
strong_idx = np.where(strong_anom)[0]
if len(strong_idx) > 0:
    print(
        f"{'№':>3} {'Час':>20} {'Temp':>7} {'Humid':>7} {'Press':>8} {'CO2':>7} {'Relay':>6} {'Методів':>8}"
    )
    print("─" * 75)
    for rank, idx in enumerate(strong_idx[:30]):
        ts = df["DateTime"].iloc[idx].strftime("%Y-%m-%d %H:%M")
        print(
            f"{rank+1:>3} {ts:>20} {X[idx,0]:>7.2f} {X[idx,1]:>7.2f} {X[idx,2]:>8.2f} {X[idx,3]:>7.1f} {X[idx,4]:>6.0f} {vote_count[idx]:>8}"
        )

# =============================================
# 13. Фінальний звіт
print("\n" + "=" * 80)
print("📊 ФІНАЛЬНИЙ ЗВІТ")
print("=" * 80)
print(f"Дані: data_clean.csv, {len(X)} рядків, {len(features)} ознак")
print(f"Ознаки: {', '.join(features)}")
print(f"Період: {df['DateTime'].iloc[0]} → {df['DateTime'].iloc[-1]}")
print(f"-" * 80)
print(f"{'Метод':<20} {'Аномалій':>10} {'Частка':>8}")
print("─" * 40)
for nm, mask in method_anoms.items():
    n = mask.sum()
    print(f"  {nm:<20} {n:>10} {n/len(X)*100:>6.1f}%")
print(f"-" * 80)
print(f"  Сильні (≥3 методи):     {n_strong:>10} {n_strong/len(X)*100:>6.1f}%")
print(f"  Ансамбль E_w p95:       {n_ens:>10} {n_ens/len(X)*100:>6.1f}%")
print("=" * 80)
print(f"📁 Графік: {os.path.abspath(op)}")
print("=" * 80)
