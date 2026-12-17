"""
Utility functions for loading SWaT and WADI datasets.
Includes data preprocessing, normalization, and attack label extraction.
"""
"""
Utility functions for loading SWaT/WADI and running fractal / Random Walk checks.

Utility functions for loading SWaT and WADI datasets.
Includes data preprocessing, normalization, and attack label extraction.

Оновлення (без скорочення існуючого API):
- Збережено окремі load_swat(), load_wadi(), compute_dfa_hurst_full(),
  compute_hurst_sliding_window(), compute_fractal_threshold(), prepare_data_for_analysis().
- Замінено deprecated fillna(method=...) на ffill()/bfill().
- Захищено нормалізацію від витоку (allow_global_minmax=False за замовчуванням).
- Додано random_walk_signal() та опціональний параметр causal у ковзному Херсті.
"""

from __future__ import annotations

import os
from pathlib import Path
import numpy as np
import pandas as pd


def load_swat(data_dir="data/swat", attack_file=None, normal_file=None):
    """
    Load SWaT dataset.

    Parameters:
    -----------
    data_dir : str
        Directory containing SWaT data files
    attack_file : str
        Path to attack data file (optional)
    normal_file : str
        Path to normal data file (optional)

    Returns:
    --------
    df : pd.DataFrame
        Combined dataframe with attacks labeled
    """
    data = {
        "normal": None,
        "attack": None,
    }

    data_path = Path(data_dir)
    if data_path.exists():
        csv_files = sorted(data_path.glob("*.csv"))
        for f in csv_files:
            fname = f.name.lower()
            if "attack" in fname or "test" in fname:
                data["attack"] = str(f)
            elif "normal" in fname or "train" in fname:
                data["normal"] = str(f)

    if attack_file:
        data["attack"] = attack_file
    if normal_file:
        data["normal"] = normal_file

    dfs = []

    if data["normal"] and os.path.exists(data["normal"]):
        print(f"Loading normal data from {data['normal']}")
        df_normal = pd.read_csv(data["normal"])
        df_normal["Label"] = 0  # Normal = 0
        dfs.append(df_normal)

    if data["attack"] and os.path.exists(data["attack"]):
        print(f"Loading attack data from {data['attack']}")
        df_attack = pd.read_csv(data["attack"])
        if "Label" not in df_attack.columns:
            if "Attack" in df_attack.columns:
                df_attack["Label"] = (df_attack["Attack"] != "Normal").astype(int)
            else:
                df_attack["Label"] = 1  # Assume all attack data is anomalous
        dfs.append(df_attack)

    if len(dfs) == 0:
        print("WARNING: SWaT data not found. Please download from:")
        print("https://itrust.sutd.edu.sg/itrust-labs_datasets/dataset_info/")
        print("Returning empty dataframe")
        return pd.DataFrame()

    df = pd.concat(dfs, ignore_index=True)
    print(f"Loaded SWaT data: {len(df)} rows, {len(df.columns)} columns")

    if "Timestamp" in df.columns or "Time" in df.columns:
        time_col = "Timestamp" if "Timestamp" in df.columns else "Time"
        df[time_col] = pd.to_datetime(df[time_col], errors="coerce")

    return df


def load_wadi(data_dir="data/wadi", attack_file=None, normal_file=None):
    """
    Load WADI dataset.

    Parameters:
    -----------
    data_dir : str
        Directory containing WADI data files
    attack_file : str
        Path to attack data file (optional)
    normal_file : str
        Path to normal data file (optional)

    Returns:
    --------
    df : pd.DataFrame
        Combined dataframe with attacks labeled
    """
    data = {
        "normal": None,
        "attack": None,
    }

    data_path = Path(data_dir)
    if data_path.exists():
        csv_files = sorted(data_path.glob("*.csv"))
        for f in csv_files:
            fname = f.name.lower()
            if "attack" in fname or "test" in fname:
                data["attack"] = str(f)
            elif "normal" in fname or "train" in fname:
                data["normal"] = str(f)

    if attack_file:
        data["attack"] = attack_file
    if normal_file:
        data["normal"] = normal_file

    dfs = []

    if data["normal"] and os.path.exists(data["normal"]):
        print(f"Loading WADI normal data from {data['normal']}")
        df_normal = pd.read_csv(data["normal"])
        df_normal["Label"] = 0
        dfs.append(df_normal)

    if data["attack"] and os.path.exists(data["attack"]):
        print(f"Loading WADI attack data from {data['attack']}")
        df_attack = pd.read_csv(data["attack"])
        if "Label" not in df_attack.columns:
            if "Attack" in df_attack.columns:
                df_attack["Label"] = (df_attack["Attack"] != "Normal").astype(int)
            else:
                df_attack["Label"] = 1
        dfs.append(df_attack)

    if len(dfs) == 0:
        print("WARNING: WADI data not found. Please download from:")
        print("https://itrust.sutd.edu.sg/itrust-labs_datasets/dataset_info/")
        print("Returning empty dataframe")
        return pd.DataFrame()

    df = pd.concat(dfs, ignore_index=True)
    print(f"Loaded WADI data: {len(df)} rows, {len(df.columns)} columns")

    return df


def random_walk_signal(n: int, sigma: float = 1.0, seed: int = 42) -> np.ndarray:
    """Класичний Random Walk (H=0.5) для контролю пастки одиничного кореня."""
    rng = np.random.default_rng(seed)
    rw = np.cumsum(rng.normal(loc=0.0, scale=sigma, size=n))
    return rw - rw[0]


def compute_dfa_hurst_full(signal, min_scale=4, max_scale=None, step=5):
    """
    Compute Hurst exponent using Detrended Fluctuation Analysis (DFA).
    Optimized full implementation.

    Parameters:
    -----------
    signal : np.ndarray
        Input time series
    min_scale : int
        Minimum window size (default: 4)
    max_scale : int
        Maximum window size (default: len(signal)//10)
    step : int
        Step size between scales (default: 5)

    Returns:
    --------
    scales : np.ndarray
        Window sizes used
    fluctuations : np.ndarray
        Fluctuation function values
    hurst : float
        Estimated Hurst exponent
    """
    signal = np.asarray(signal, dtype=float)
    N = len(signal)
    if N < max(8, min_scale * 2):
        empty = np.array([], dtype=float)
        return empty, empty, 0.5

    if max_scale is None:
        max_scale = max(min_scale + step, N // 10)
    max_scale = min(max_scale, max(min_scale, N // 2))

    mean_val = np.nanmean(signal)
    y = np.cumsum(np.nan_to_num(signal - mean_val, nan=0.0))

    scales = np.arange(min_scale, max_scale + 1, max(1, step))
    fluctuations = np.zeros(len(scales))

    for i, n in enumerate(scales):
        if n < min_scale:
            fluctuations[i] = np.nan
            continue

        n_windows = N // n
        if n_windows < 1:
            fluctuations[i] = np.nan
            continue

        rms = []
        for w in range(n_windows):
            start = w * n
            end = start + n

            y_segment = y[start:end]
            x = np.arange(n)

            coeffs = np.polyfit(x, y_segment, 1)
            trend = np.polyval(coeffs, x)

            diff = y_segment - trend
            rms.append(np.sqrt(np.mean(diff ** 2)))

        fluctuations[i] = np.mean(rms)

    valid = np.isfinite(fluctuations) & (fluctuations > 0)
    scales_valid = scales[valid]
    fluc_valid = fluctuations[valid]

    if len(scales_valid) < 2:
        return scales, fluctuations, 0.5

    log_s = np.log(scales_valid)
    log_f = np.log(fluc_valid)

    coeffs = np.polyfit(log_s, log_f, 1)
    hurst = float(np.clip(coeffs[0], 0.05, 1.5))

    return scales, fluctuations, hurst


def compute_hurst_sliding_window(
    signal,
    window_size=200,
    step=50,
    min_scale=4,
    max_scale=None,
    dfa_step=5,
    causal=True,
):
    """
    Compute Hurst exponent using sliding windows.

    Parameters:
    -----------
    signal : np.ndarray
        Input time series
    window_size : int
        Size of sliding window
    step : int
        Step size between windows
    min_scale, max_scale, dfa_step : int
        Parameters for DFA computation
    causal : bool
        If True, index is placed at the right edge (end - 1) to avoid future leakage.

    Returns:
    --------
    hurst_series : pd.Series
        Time series of Hurst exponents
    """
    signal = np.asarray(signal, dtype=float)
    N = len(signal)

    hurst_values = []
    indices = []

    for start in range(0, N - window_size + 1, max(1, step)):
        end = start + window_size
        segment = signal[start:end]

        _, _, h = compute_dfa_hurst_full(
            segment,
            min_scale=min_scale,
            max_scale=max_scale,
            step=dfa_step,
        )
        hurst_values.append(h)
        indices.append((end - 1) if causal else (start + window_size // 2))

    return pd.Series(hurst_values, index=indices, dtype=float)


def compute_fractal_threshold(
    signal_normal,
    k=3,
    n_min=10,
    n_max=100,
    hurst=0.5,
    base_sigma=None,
):
    """
    Compute fractal-based adaptive threshold.

    Formula: T(t,n) = μ_t ± k · σ_0 · n^(H(t) - 0.5)

    Parameters:
    -----------
    signal_normal : np.ndarray
        Normal signal segment for computing base statistics
    k : float
        Threshold multiplier (default: 3)
    n_min, n_max : int
        Range of aggregation scales
    hurst : float
        Hurst exponent (default: 0.5 for random walk)
    base_sigma : float
        Base standard deviation (if None, computed from signal_normal)

    Returns:
    --------
    upper_threshold : float
        Upper threshold
    lower_threshold : float
        Lower threshold
    """
    normal_arr = np.asarray(signal_normal, dtype=float)
    mu_t = float(np.mean(normal_arr))
    sigma_0 = float(base_sigma) if base_sigma is not None else float(np.std(normal_arr))
    if sigma_0 <= 1e-10:
        sigma_0 = 1.0

    n_range = np.arange(n_min, n_max + 1, dtype=float)
    scaling = n_range ** (hurst - 0.5)
    thresholds = k * sigma_0 * scaling

    upper_threshold = mu_t + float(np.max(thresholds))
    lower_threshold = mu_t - float(np.max(thresholds))

    return upper_threshold, lower_threshold


def prepare_data_for_analysis(
    df,
    sensor_columns=None,
    normalize=True,
    allow_global_minmax=False,
):
    """
    Prepare dataframe for anomaly detection analysis.

    Parameters:
    -----------
    df : pd.DataFrame
        Raw data dataframe
    sensor_columns : list
        List of sensor column names
    normalize : bool
        Whether to normalize the data
    allow_global_minmax : bool
        Explicitly opt in to global min-max scaling (disabled by default to avoid leakage).

    Returns:
    --------
    df_clean : pd.DataFrame
        Cleaned and prepared dataframe
    sensor_columns : list
        Selected sensor columns
    """
    df_clean = df.copy()

    if sensor_columns is None:
        exclude_cols = ["Timestamp", "Time", "Label", "Attack", "Date", "datetime"]
        sensor_columns = [
            c
            for c in df_clean.columns
            if c not in exclude_cols and pd.api.types.is_numeric_dtype(df_clean[c])
        ]

    print(f"Using {len(sensor_columns)} sensor columns")

    if sensor_columns:
        df_clean[sensor_columns] = df_clean[sensor_columns].ffill().bfill()

        if normalize and allow_global_minmax:
            for col in sensor_columns:
                col_min = df_clean[col].min()
                col_max = df_clean[col].max()
                if col_max - col_min > 0:
                    df_clean[col] = (df_clean[col] - col_min) / (col_max - col_min)

    return df_clean, sensor_columns


if __name__ == "__main__":
    print("Testing utility functions...")
    rng = np.random.default_rng(42)

    test_signal = rng.standard_normal(1000)
    scales, fluc, hurst = compute_dfa_hurst_full(test_signal)
    print(f"Test signal Hurst exponent: {hurst:.4f} (expected ~0.5 for white noise)")

    rw = random_walk_signal(1000, sigma=1.0, seed=42)
    _, _, h_rw = compute_dfa_hurst_full(rw)
    print(f"Random walk Hurst exponent: {h_rw:.4f} (expected ~0.5 for I(1) random walk)")

    def fbm_sample(N, hurst=0.7):
        x = np.zeros(N)
        x[0] = rng.standard_normal()
        for i in range(1, N):
            rho = (i + 1) ** (2 * hurst) - 2 * i ** (2 * hurst) + (i - 1) ** (2 * hurst)
            x[i] = rho * x[0] + np.sqrt(max(0.0, 1 - rho ** 2)) * rng.standard_normal()
        return np.cumsum(x)

    fbm_signal = fbm_sample(1000, hurst=0.7)
    _, _, h_fbm = compute_dfa_hurst_full(fbm_signal)
    print(f"FBM signal Hurst exponent: {h_fbm:.4f} (expected ~0.7)")

    print("\nUtility functions loaded successfully!")