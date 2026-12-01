import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os
from sklearn.metrics import roc_auc_score
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn as nn

# =========================
# CREATE DATA FOLDER
# =========================
os.makedirs("data", exist_ok=True)

# =========================
# DATASET
# =========================
def load_dataset():
    t = np.arange(0, 2000)
    P = 50 + 2*np.sin(t/100) + np.random.normal(0, 0.5, len(t))
    T = 280 + 5*np.sin(t/200) + np.random.normal(0, 0.5, len(t))
    Q = 10 + np.sin(t/50) + np.random.normal(0, 0.1, len(t))
    
    # drift
    Q[1000:] += np.linspace(0, 2, 1000)
    
    # anomalies
    y = np.zeros(len(t))
    idx = np.random.choice(len(t), 100, replace=False)
    Q[idx] += np.random.normal(3, 0.5, len(idx))
    y[idx] = 1
    
    X = np.vstack([P,T,Q]).T
    return X, y

X, y_true = load_dataset()

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# =========================
# KALMAN
# =========================
def kalman(signal):
    x_hat = np.zeros_like(signal)
    P = 1
    Qk = 0.01
    R = 0.1
    for t in range(1, len(signal)):
        x_hat[t] = x_hat[t-1]
        P += Qk
        K = P/(P+R)
        x_hat[t] += K*(signal[t]-x_hat[t])
        P = (1-K)*P
    return np.abs(signal-x_hat)

kalman_scores = kalman(X_scaled[:,2])

# =========================
# AUTOENCODER
# =========================
class AE(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(3, 8),
            nn.ReLU(),
            nn.Linear(8, 3)
        )
    def forward(self,x):
        return self.net(x)

model = AE()
opt = torch.optim.Adam(model.parameters(), lr=0.01)
loss_fn = nn.MSELoss()

Xt = torch.tensor(X_scaled, dtype=torch.float32)

for _ in range(30):
    opt.zero_grad()
    out = model(Xt)
    loss = loss_fn(out, Xt)
    loss.backward()
    opt.step()

with torch.no_grad():
    ae_scores = torch.abs(model(Xt)-Xt).mean(dim=1).numpy()

# =========================
# ISOLATION FOREST
# =========================
iso = IsolationForest(contamination=0.05)
iso.fit(X_scaled)
iso_scores = -iso.score_samples(X_scaled)

# =========================
# LSTM
# =========================
class LSTM(nn.Module):
    def __init__(self):
        super().__init__()
        self.lstm = nn.LSTM(3,16,batch_first=True)
        self.fc = nn.Linear(16,3)
    def forward(self,x):
        o,_ = self.lstm(x)
        return self.fc(o)

def seq(data, L=10):
    return np.array([data[i:i+L] for i in range(len(data)-L)])

Xseq = seq(X_scaled)
Xt_seq = torch.tensor(Xseq, dtype=torch.float32)

lstm = LSTM()
opt = torch.optim.Adam(lstm.parameters(), lr=0.01)

for _ in range(10):
    opt.zero_grad()
    out = lstm(Xt_seq)
    loss = loss_fn(out, Xt_seq)
    loss.backward()
    opt.step()

with torch.no_grad():
    pred = lstm(Xt_seq)
    lstm_scores = torch.abs(pred - Xt_seq).mean(dim=(1,2)).numpy()

lstm_scores = np.concatenate([np.zeros(10), lstm_scores])

# =========================
# 🔥 DEC METHOD (твій метод)
# =========================

def DEC(X, kalman_s, ae_s, iso_s, lstm_s):
    P, T, Q = X[:,0], X[:,1], X[:,2]
    
    # 1. PHYSICS CONSISTENCY (спрощено)
    Z = P / (T + 1e-6)
    C = 1 - np.abs(Z - np.mean(Z)) / (np.std(Z)+1e-6)
    
    # 2. BALANCE (градієнт потоку)
    dQ = np.abs(np.gradient(Q))
    B = 1 - dQ / (np.max(dQ)+1e-6)
    
    # 3. ML FUSION
    ml_score = (ae_s + iso_s + lstm_s) / 3
    
    # 4. FINAL DEC SCORE
    Q_score = 0.3*C + 0.3*B + 0.4*(1-ml_score)
    
    anomaly_score = 1 - Q_score
    
    return anomaly_score

dec_scores = DEC(X_scaled, kalman_scores, ae_scores, iso_scores, lstm_scores)

# =========================
# ROC
# =========================
def auc(y, s):
    try:
        return roc_auc_score(y,s)
    except:
        return np.nan

results = pd.DataFrame({
    "Model":["Kalman","AE","IForest","LSTM","DEC"],
    "ROC_AUC":[
        auc(y_true, kalman_scores),
        auc(y_true, ae_scores),
        auc(y_true, iso_scores),
        auc(y_true, lstm_scores),
        auc(y_true, dec_scores)
    ]
})

print(results)

# =========================
# SAVE TABLE
# =========================
results.to_csv("data/results.csv", index=False)

# =========================
# PLOTS
# =========================

# time series
plt.figure(figsize=(10,5))
plt.plot(X_scaled[:,2], label="Flow")
plt.scatter(np.where(y_true==1), X_scaled[y_true==1,2], color='red')
plt.title("Time-series with anomalies")
plt.legend()
plt.grid()
plt.savefig("data/timeseries.png")
plt.close()

# model comparison
plt.figure()
plt.bar(results["Model"], results["ROC_AUC"])
plt.title("Model Comparison")
plt.ylabel("ROC-AUC")
plt.grid()
plt.savefig("data/model_comparison.png")
plt.close()

print("✅ Results saved in /data folder")