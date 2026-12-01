"""
Ансамбль: Kalman + Fractal DFA + Autoencoder
Порівняння всіх методів виявлення аномалій на NAB Machine Temperature
"""

import os
import numpy as np
import pandas as pd
import requests, io
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

import matplotlib

matplotlib.use("Agg")

PLOTS_DIR = "plots"
os.makedirs(PLOTS_DIR, exist_ok=True)

# =============================================
# 1. Дані
print("Завантаження NAB Machine Temperature...")
url = "https://raw.githubusercontent.com/numenta/NAB/master/data/realKnownCause/machine_temperature_system_failure.csv"
df = pd.read_csv(io.StringIO(requests.get(url).text))
ts_str = df["timestamp"].values
data = df["value"].values.astype(np.float64)
t = np.arange(len(data))
print(
    f"✅ {len(data)} точок, [{data.min():.2f}, {data.max():.2f}], μ={data.mean():.2f}, σ={data.std():.2f}"
)

# 2. Ground truth
gt_ts = [
    "2013-12-11 06:00:00",
    "2013-12-16 17:25:00",
    "2014-01-28 13:55:00",
    "2014-02-08 14:30:00",
]
gt_idx = []
for ts in gt_ts:
    m = np.where(ts_str == ts)[0]
    gt_idx.append(
        int(m[0])
        if len(m)
        else int(
            np.argmin(
                np.abs(pd.to_datetime(ts_str) - pd.to_datetime(ts).total_seconds())
            )
        )
    )
gt_idx = np.array(gt_idx)
n_gt = len(gt_idx)
TOL = 120


def metrics(det_idx, gt, tol):
    tp = fp = 0
    for d in det_idx:
        if any(abs(d - g) <= tol for g in gt):
            tp += 1
        else:
            fp += 1
    fn = sum(1 for g in gt if not any(abs(d - g) <= tol for d in det_idx))
    pr = tp / (tp + fp) if tp + fp else 0
    rc = tp / (tp + fn) if tp + fn else 0
    f1 = 2 * pr * rc / (pr + rc) if pr + rc else 0
    return {"TP": tp, "FP": fp, "FN": fn, "P": pr, "R": rc, "F1": f1, "N": len(det_idx)}


def roc(y_true, y_scores):
    d = np.argsort(y_scores)[::-1]
    yt, ys = y_true[d], y_scores[d]
    ti = np.r_[np.where(np.diff(ys))[0], len(yt) - 1]
    tps = np.cumsum(yt)[ti]
    fps = 1 + ti - tps
    np_, nn = np.sum(yt), len(yt) - np.sum(yt)
    if np_ == 0 or nn == 0:
        return np.array([0, 1]), np.array([0, 1]), 0.5
    fpr = np.r_[0, fps / nn]
    tpr = np.r_[0, tps / np_]
    return fpr, tpr, np.trapezoid(tpr, fpr)


# =============================================
# 3. Kalman
class KF:
    def __init__(s, q=0.01, r=0.1, p=1000):
        s.x, s.P, s.Q, s.R = 0, p, q, r

    def step(s, z):
        s.P += s.Q
        k = s.P / (s.P + s.R)
        s.x += k * (z - s.x)
        s.P *= 1 - k
        return s.x


def kf_smooth(x, q=0.01, r=0.1):
    f = KF(q, r)
    f.x = x[0]
    f.P = 1000
    return np.array([f.step(v) for v in x])


print("\n🔄 Kalman...")
dk = kf_smooth(data, q=0.05, r=0.2)
print(f"   MSE noise: {np.mean((data-dk)**2):.4f}")


# =============================================
# 4. DFA
def dfa(s, w=100, step=5):
    N = len(s)
    idx = list(range(w, N, step))
    if idx[-1] != N - 1:
        idx.append(N - 1)
    H = np.full(len(idx), 0.5)
    for j, i in enumerate(idx):
        sub = s[i - w : i]
        n = len(sub)
        Y = np.cumsum(sub - sub.mean())
        sc = np.unique(
            np.floor(np.logspace(np.log10(10), np.log10(max(n // 4, 11)), 12)).astype(
                int
            )
        )
        sc = sc[sc >= 10]
        if len(sc) < 3:
            continue
        fv, sv = [], []
        for ns in sc:
            ns2 = n // ns
            if ns2 < 2:
                continue
            err = []
            for sg in range(ns2):
                a, b = sg * ns, (sg + 1) * ns
                A = np.column_stack([np.arange(ns), np.ones(ns)])
                c = np.linalg.lstsq(A, Y[a:b], rcond=None)[0]
                err.append(np.mean((Y[a:b] - (c[0] * np.arange(ns) + c[1])) ** 2))
            fv.append(np.sqrt(np.mean(err)))
            sv.append(ns)
        if len(fv) < 3:
            continue
        fv = np.array(fv)
        v = fv > 0
        if v.sum() > 2:
            H[j] = np.clip(
                np.polyfit(np.log(np.array(sv)[v]), np.log(fv[v]), 1)[0], 0.1, 0.9
            )
        if j % 500 == 0:
            print(f"   DFA {j}/{len(idx)}")
    return np.clip(np.interp(np.arange(N), idx, H), 0.1, 0.9)


print("\n⏳ DFA (raw)...")
Hr = dfa(data)
print("\n⏳ DFA (Kalman)...")
Hk = dfa(dk)
print(f"   H_raw={Hr[100:].mean():.4f}, H_kalman={Hk[100:].mean():.4f}")

# =============================================
# 5. Фрактальні пороги
k_f, n_w = 3.0, 100
s0 = np.std(data[:n_w])
s0k = np.std(dk[:n_w])
mu = pd.Series(data).rolling(n_w, min_periods=1).mean().values
muk = pd.Series(dk).rolling(n_w, min_periods=1).mean().values
er = Hr - 0.5
ek = Hk - 0.5
Tr_up = mu + k_f * s0 * (n_w**er)
Tr_lo = mu - k_f * s0 * (n_w**er)
Tk_up = muk + k_f * s0k * (n_w**ek)
Tk_lo = muk - k_f * s0k * (n_w**ek)


# =============================================
# 6. Autoencoder
class AE(nn.Module):
    def __init__(s, d):
        super().__init__()
        s.e = nn.Sequential(
            nn.Linear(d, 32), nn.ReLU(), nn.Dropout(0.2), nn.Linear(32, 16), nn.ReLU()
        )
        s.d = nn.Sequential(nn.Linear(16, 32), nn.ReLU(), nn.Linear(32, d))

    def forward(s, x):
        return s.d(s.e(x))


print("\n🧠 Autoencoder...")
dm, ds = data[:1000].mean(), data[:1000].std()
Xn = ((data[:1000] - dm) / ds).reshape(-1, 1)
Xa = ((data - dm) / ds).reshape(-1, 1)
xt, xa = torch.FloatTensor(Xn), torch.FloatTensor(Xa)
ae = AE(1)
opt = optim.Adam(ae.parameters(), lr=0.001)
ld = DataLoader(TensorDataset(xt), batch_size=32, shuffle=True)
for ep in range(100):
    for (b,) in ld:
        l = nn.MSELoss()(ae(b), b)
        opt.zero_grad()
        l.backward()
        opt.step()
    if ep % 25 == 0:
        print(f"   ep {ep:3d} loss={l.item():.6f}")
ae.eval()
with torch.no_grad():
    rec = ae(xa).numpy().flatten()
mse = (Xa.flatten() - rec) ** 2
ae_sc = mse / (mse.max() + 1e-8)


# =============================================
# 7. Distance-based scores (не бінарні!)
# Кожна точка має score = відстань до найближчого порогу
def dist_score(values, upper, lower):
    d_up = np.maximum(values - upper, 0)
    d_lo = np.maximum(lower - values, 0)
    d = np.maximum(d_up, d_lo)
    return d / (d.max() + 1e-8)


fs_raw = dist_score(data, Tr_up, Tr_lo)  # фрактальний сирий
fs_kal = dist_score(data, Tk_up, Tk_lo)  # фрактальний з H(Kalman), але на сирих даних
fs_3s = np.abs(data - data.mean()) / data.std()  # 3σ distance
fs_3s = np.clip(fs_3s / 4, 0, 1)  # нормалізуємо до [0,1]

# Бінарні індекси
i_3s = np.where(
    (data > data.mean() + 3 * data.std()) | (data < data.mean() - 3 * data.std())
)[0]
i_fr = np.where((data > Tr_up) | (data < Tr_lo))[0]
i_fk = np.where((data > Tk_up) | (data < Tk_lo))[0]
i_ae = np.where(mse > np.percentile(mse, 97))[0]

# =============================================
# 8. ТАБЛИЦЯ індивідуальних методів
print("\n" + "=" * 85)
print("📊 ІНДИВІДУАЛЬНІ МЕТОДИ")
print("=" * 85)
R = {}
for nm, idx, sc in [
    ("3σ", i_3s, fs_3s),
    ("Фрактальний (сирий)", i_fr, fs_raw),
    ("Фрактальний (Kalman-H)", i_fk, fs_kal),
    ("Autoencoder", i_ae, ae_sc),
]:
    m = metrics(idx, gt_idx, TOL)
    R[nm] = {"idx": idx, "sc": sc, **m}
    print(
        f"  {nm:<25} N={m['N']:>5} TP={m['TP']:>4} FP={m['FP']:>4} FN={m['FN']:>2} P={m['P']:.3f} R={m['R']:.3f} F1={m['F1']:.3f}"
    )

# =============================================
# 9. АНСАМБЛІ — зважене комбінування distance-based scores
print("\n" + "=" * 85)
print("📊 АНСАМБЛІ")
print("=" * 85)

ens = {}

# E1: Fractal(Kalman-H) + AE
e1_sc = 0.5 * fs_kal + 0.5 * ae_sc
for pct in range(93, 100):
    thr = np.percentile(e1_sc, pct)
    idx = np.where(e1_sc >= thr)[0]
    m = metrics(idx, gt_idx, TOL)
    ens[f"E1 F(K)+AE p{pct}"] = {"idx": idx, "sc": e1_sc, **m}

# E2: 3σ + Fractal(Kalman-H) + AE
e2_sc = 0.33 * fs_3s + 0.34 * fs_kal + 0.33 * ae_sc
for pct in range(93, 100):
    thr = np.percentile(e2_sc, pct)
    idx = np.where(e2_sc >= thr)[0]
    m = metrics(idx, gt_idx, TOL)
    ens[f"E2 3σ+F(K)+AE p{pct}"] = {"idx": idx, "sc": e2_sc, **m}

# E3: Fractal(raw) + AE
e3_sc = 0.5 * fs_raw + 0.5 * ae_sc
for pct in range(93, 100):
    thr = np.percentile(e3_sc, pct)
    idx = np.where(e3_sc >= thr)[0]
    m = metrics(idx, gt_idx, TOL)
    ens[f"E3 F(raw)+AE p{pct}"] = {"idx": idx, "sc": e3_sc, **m}

# E4: Всі 4 методи
e4_sc = 0.25 * fs_3s + 0.25 * fs_raw + 0.25 * fs_kal + 0.25 * ae_sc
for pct in range(93, 100):
    thr = np.percentile(e4_sc, pct)
    idx = np.where(e4_sc >= thr)[0]
    m = metrics(idx, gt_idx, TOL)
    ens[f"E4 ALL p{pct}"] = {"idx": idx, "sc": e4_sc, **m}

# Сортуємо за F1
sorted_ens = sorted(ens.items(), key=lambda x: x[1]["F1"], reverse=True)

print(
    f"{'Метод':<28} {'N':>5} {'TP':>4} {'FP':>4} {'FN':>2} {'P':>6} {'R':>6} {'F1':>6}"
)
print("─" * 65)
for nm, r in sorted_ens[:15]:
    print(
        f"  {nm:<28} {r['N']:>5} {r['TP']:>4} {r['FP']:>4} {r['FN']:>2} {r['P']:>6.3f} {r['R']:>6.3f} {r['F1']:>6.3f}"
    )

# Найкращий
best_nm, best_r = sorted_ens[0]
# Найкращий індивідуальний
best_ind = max(R.items(), key=lambda x: x[1]["F1"])

print(f"\n   🏆 Найкращий індивідуальний: {best_ind[0]} (F1={best_ind[1]['F1']:.3f})")
print(f"   🏆 Найкращий ансамбль: {best_nm} (F1={best_r['F1']:.3f})")

# =============================================
# 10. ГРАФІКИ
fig = plt.figure(figsize=(20, 12))
gs = GridSpec(2, 3, hspace=0.35, wspace=0.3)

# 1. Температура + найкращий ансамбль
ax = fig.add_subplot(gs[0, :])
ax.plot(t, data, "steelblue", lw=0.6, alpha=0.7, label="Температура")
br = best_r
ax.scatter(
    t[br["idx"]],
    data[br["idx"]],
    c="orange",
    s=60,
    edgecolors="darkorange",
    lw=1.5,
    zorder=5,
    marker="o",
    facecolors="none",
    label=f'{best_nm} (N={br["N"]}, TP={br["TP"]}, F1={br["F1"]:.3f})',
)
for i, gi in enumerate(gt_idx):
    ax.axvline(x=gi, color="magenta", ls=":", alpha=0.3, label="GT" if i == 0 else "")
ax.set_xlabel("Часовий відлік k (t)", fontsize=11)
ax.set_ylabel("Температура (°C)", fontsize=11)
ax.set_title(
    f'Найкращий ансамбль: {best_nm} (F1={best_r["F1"]:.3f})',
    fontsize=13,
    fontweight="bold",
)
ax.legend(fontsize=8, loc="upper left", framealpha=0.9)
ax.grid(True, alpha=0.3)

# 2. F1 bar chart
ax2 = fig.add_subplot(gs[1, 0])
all_nms = list(R.keys()) + [nm for nm, _ in sorted_ens[:8]]
all_f1 = [R[n]["F1"] for n in list(R.keys())] + [
    ens[nm]["F1"] for nm, _ in sorted_ens[:8]
]
clr = ["#FF5722" if f == max(all_f1) else "#90CAF9" for f in all_f1]
ax2.barh(all_nms[::-1], all_f1[::-1], color=clr[::-1], edgecolor="gray", height=0.5)
for n2, f2 in zip(all_nms[::-1], all_f1[::-1]):
    ax2.text(f2 + 0.01, all_nms[::-1].index(n2), f"{f2:.3f}", va="center", fontsize=7)
ax2.set_xlabel("F1-score")
ax2.set_title("F1 порівняння", fontweight="bold")
ax2.set_xlim(0, max(all_f1) * 1.15)
ax2.grid(axis="x", alpha=0.3)

# 3. ROC
ax3 = fig.add_subplot(gs[1, 1])
y_true_b = np.zeros(len(data), dtype=int)
for gi in gt_idx:
    y_true_b[max(0, gi - TOL) : min(len(data), gi + TOL)] = 1
for nm in ["3σ", "Фрактальний (сирий)", "Фрактальний (Kalman-H)", "Autoencoder"]:
    r = R[nm]
    if r["sc"] is not None:
        fpr, tpr, auc = roc(y_true_b, r["sc"])
        ax3.plot(fpr, tpr, lw=2, label=f"{nm} (AUC={auc:.3f})")
# Найкращий ансамбль
fpr, tpr, auc = roc(y_true_b, best_r["sc"])
ax3.plot(fpr, tpr, lw=2.5, color="red", label=f"{best_nm} (AUC={auc:.3f})")
ax3.plot([0, 1], [0, 1], "k--", alpha=0.3)
ax3.set_xlabel("FPR")
ax3.set_ylabel("TPR")
ax3.set_title("ROC-криві", fontweight="bold")
ax3.legend(fontsize=6.5, loc="lower right", framealpha=0.9)
ax3.grid(True, alpha=0.3)

# 4. H(t) raw vs Kalman
ax4 = fig.add_subplot(gs[1, 2])
ax4.plot(t[100:], Hr[100:], "blue", lw=0.8, alpha=0.7, label="H(t) raw")
ax4.plot(t[100:], Hk[100:], "purple", lw=1.0, alpha=0.8, label="H(t) Kalman")
ax4.axhline(y=0.5, color="r", ls="--", lw=1, alpha=0.5)
ax4.set_xlabel("k (t)")
ax4.set_ylabel("H")
ax4.set_title("H(t): raw vs Kalman", fontweight="bold")
ax4.set_ylim(0, 1)
ax4.legend(fontsize=8)
ax4.grid(True, alpha=0.3)

fig.suptitle(
    "Ансамбль Kalman + Fractal DFA + Autoencoder", fontsize=14, fontweight="bold"
)
op = os.path.join(PLOTS_DIR, "ensemble_kalman_fractal_ae.png")
fig.savefig(op, dpi=300, bbox_inches="tight")
print(f"\n✅ Графік: {op}")
plt.close(fig)

# =============================================
# 11. ФІНАЛЬНА ТАБЛИЦЯ
print("\n" + "=" * 90)
print("📋 ФІНАЛЬНА ТАБЛИЦЯ")
print("=" * 90)
print(
    f"{'Метод':<30} {'N':>5} {'TP':>4} {'FP':>4} {'FN':>2} {'Prec':>6} {'Rec':>6} {'F1':>6}"
)
print("─" * 70)
for nm in R:
    r = R[nm]
    print(
        f"  {nm:<30} {r['N']:>5} {r['TP']:>4} {r['FP']:>4} {r['FN']:>2} {r['P']:>6.3f} {r['R']:>6.3f} {r['F1']:>6.3f}"
    )
print("  " + "─" * 66)
for nm, r in sorted_ens[:5]:
    print(
        f"  {nm:<30} {r['N']:>5} {r['TP']:>4} {r['FP']:>4} {r['FN']:>2} {r['P']:>6.3f} {r['R']:>6.3f} {r['F1']:>6.3f}"
    )
print("=" * 90)
print(f"\n🏆 Переможець: {best_nm} — F1={best_r['F1']:.3f}")
print(f"   vs 3σ baseline: F1={R['3σ']['F1']:.3f}")
improvement = (best_r["F1"] - R["3σ"]["F1"]) / R["3σ"]["F1"] * 100
print(f"   Покращення: {improvement:+.1f}%")
print("=" * 90)
