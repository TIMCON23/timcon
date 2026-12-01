"""
Experiment on WADI Dataset
Метод подвійного контролю з фрактальною корекцією на датасеті WADI

This script:
1. Loads WADI dataset (normal + attack data)
2. Focuses on gradual drift + cyber-attacks
3. Computes metrics: Precision, Recall, F1-score with tolerance window
4. Calculates lead-time (Pre-alarm → actual attack)
5. Compares with 3σ, Isolation Forest, Autoencoder
6. Generates visualization plots

Author: Середюк О.Є., Труфан М.М.
Date: 10 квітня 2026
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from sklearn.ensemble import IsolationForest
from sklearn.metrics import precision_score, recall_score, f1_score
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from double_control_fractal import DoubleControlFractal, MetricsCalculator
from utils import load_wadi, compute_hurst_sliding_window, prepare_data_for_analysis

# Try to import tensorflow for autoencoder
try:
    import tensorflow as tf
    from tensorflow import keras
    TENSORFLOW_AVAILABLE = True
except ImportError:
    TENSORFLOW_AVAILABLE = False
    print("WARNING: TensorFlow not available. Autoencoder comparison will be skipped.")


class WADIExperiment:
    """
    Complete experiment runner for WADI dataset.
    WADI is particularly important for testing gradual drift detection.
    """
    
    def __init__(self, data_dir="data/wadi", output_dir="plots/wadi_results"):
        self.data_dir = data_dir
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        
        self.df = None
        self.sensor_columns = []
        self.signal = None
        self.labels = None
        
        # Results storage
        self.results = {}
    
    def load_data(self, sensor_col=None):
        """Load and prepare WADI data."""
        print("="*70)
        print("LOADING WADI DATASET")
        print("="*70)
        
        self.df = load_wadi(self.data_dir)
        
        if self.df.empty:
            print("No WADI data found. Generating synthetic WADI-like data...")
            self._generate_synthetic_wadi()
            return
        
        # Prepare data
        self.df, self.sensor_columns = prepare_data_for_analysis(self.df)
        
        # Select sensor (or use first one)
        if sensor_col is None:
            sensor_col = self.sensor_columns[0]
            print(f"Using sensor: {sensor_col}")
        
        self.signal = self.df[sensor_col].values
        self.labels = self.df['Label'].values if 'Label' in self.df.columns else np.zeros(len(self.signal))
        
        print(f"Signal length: {len(self.signal)}")
        print(f"Anomaly rate: {np.mean(self.labels):.4f}")
    
    def _generate_synthetic_wadi(self):
        """
        Generate WADI-like synthetic data with gradual drift.
        WADI is known for gradual drift anomalies and cyber-attacks.
        """
        print("Generating synthetic WADI-like data with gradual drift...")
        
        np.random.seed(42)
        N_normal = 6000
        N_drift = 1500
        N_attack = 1000
        N_recovery = 500
        
        # Normal operation (multiple patterns)
        t_normal = np.linspace(0, 120, N_normal)
        normal = (30 + 8 * np.sin(0.08 * t_normal) + 
                  4 * np.cos(0.03 * t_normal) + 
                  2 * np.sin(0.2 * t_normal) + 
                  np.random.randn(N_normal) * 1.5)
        
        # Gradual drift (characteristic of WADI)
        t_drift = np.linspace(0, 1, N_drift)
        drift = normal[-1] + 8 * t_drift**1.5 + np.random.randn(N_drift) * 2
        
        # Cyber-attack (sudden changes)
        t_attack = np.linspace(0, 1, N_attack)
        attack = (drift[-1] + 15 * np.sin(10 * t_attack) + 
                  np.random.randn(N_attack) * 4 + 10)
        
        # Recovery phase
        t_recovery = np.linspace(0, 1, N_recovery)
        recovery = (attack[-1] * (1 - t_recovery) + normal[-1] * t_recovery + 
                   np.random.randn(N_recovery) * 2)
        
        # Combine
        self.signal = np.concatenate([normal, drift, attack, recovery])
        
        # Labels
        self.labels = np.concatenate([
            np.zeros(N_normal),  # Normal
            np.ones(N_drift),    # Gradual drift
            np.ones(N_attack),   # Cyber-attack
            np.zeros(N_recovery) # Recovery
        ])
        
        self.sensor_columns = ['Synthetic_Sensor']
        
        print(f"Generated {len(self.signal)} points")
        print(f"Gradual drift starts at: {N_normal}")
        print(f"Cyber-attack starts at: {N_normal + N_drift}")
    
    def run_double_control(self, **kwargs):
        """Run the proposed double control method."""
        print("\n" + "="*70)
        print("RUNNING DOUBLE CONTROL FRACTAL METHOD")
        print("="*70)
        
        # Find normal segment (first 20% of data)
        normal_end = len(self.signal) // 5
        normal_segment = self.signal[:normal_end]
        
        # Initialize detector
        detector = DoubleControlFractal(
            window_size=kwargs.get('window_size', 200),
            hurst_step=kwargs.get('hurst_step', 50),
            k=kwargs.get('k', 3.0),
            voting_mode=kwargs.get('voting_mode', 'majority')
        )
        
        # Run detection
        alarms, details = detector.detect(
            self.signal,
            normal_segment=normal_segment,
            return_details=True
        )
        
        # Calculate metrics
        calc = MetricsCalculator()
        prec, rec, f1 = calc.point_metrics(alarms, self.labels, tolerance=50)
        
        # Lead time (for first anomaly)
        anomaly_start = np.where(self.labels == 1)[0][0] if np.any(self.labels) else None
        lead_time = None
        if anomaly_start is not None:
            lead_time = detector.get_lead_time(anomaly_start, tolerance=200)
        
        # Also compute lead time for cyber-attack specifically
        cyber_attack_start = None
        for i in range(len(self.labels) - 1):
            if self.labels[i] == 1 and self.labels[i+1] == 1:
                # Check if this is after drift phase (sudden change)
                if i > len(self.labels) // 2:
                    cyber_attack_start = i
                    break
        
        lead_time_cyber = None
        if cyber_attack_start is not None:
            lead_time_cyber = detector.get_lead_time(cyber_attack_start, tolerance=200)
        
        self.results['double_control'] = {
            'alarms': alarms,
            'details': details,
            'precision': prec,
            'recall': rec,
            'f1': f1,
            'lead_time': lead_time,
            'lead_time_cyber_attack': lead_time_cyber
        }
        
        print(f"\nDouble Control Results:")
        print(f"  Precision: {prec:.4f}")
        print(f"  Recall:    {rec:.4f}")
        print(f"  F1-Score:  {f1:.4f}")
        if lead_time is not None:
            print(f"  Lead time (gradual drift): {lead_time} points")
        if lead_time_cyber is not None:
            print(f"  Lead time (cyber-attack): {lead_time_cyber} points")
        
        return alarms
    
    def run_sigma_method(self):
        """Run classical 3σ (three-sigma) method."""
        print("\n" + "="*70)
        print("RUNNING 3σ METHOD")
        print("="*70)
        
        # Compute rolling statistics
        window = 200
        rolling_mean = pd.Series(self.signal).rolling(window=window, center=True).mean()
        rolling_std = pd.Series(self.signal).rolling(window=window, center=True).std()
        
        # 3σ thresholds
        upper = rolling_mean + 3 * rolling_std
        lower = rolling_mean - 3 * rolling_std
        
        # Alarms
        alarms = ((self.signal > upper) | (self.signal < lower)).astype(int).values.copy()
        
        # Fill NaN from rolling
        alarms[:window//2] = 0
        alarms[-window//2:] = 0
        
        # Metrics
        prec, rec, f1 = MetricsCalculator.point_metrics(alarms, self.labels, tolerance=50)
        
        self.results['3sigma'] = {
            'alarms': alarms,
            'precision': prec,
            'recall': rec,
            'f1': f1
        }
        
        print(f"3σ Results:")
        print(f"  Precision: {prec:.4f}")
        print(f"  Recall:    {rec:.4f}")
        print(f"  F1-Score:  {f1:.4f}")
        
        return alarms
    
    def run_isolation_forest(self, **kwargs):
        """Run Isolation Forest."""
        print("\n" + "="*70)
        print("RUNNING ISOLATION FOREST")
        print("="*70)
        
        # Prepare features (use signal + lag features)
        signal_series = pd.Series(self.signal)
        df_features = pd.DataFrame({
            'signal': self.signal,
            'lag_1': signal_series.shift(1),
            'lag_2': signal_series.shift(2),
            'diff_1': signal_series.diff(),
            'rolling_mean': signal_series.rolling(50).mean(),
            'rolling_std': signal_series.rolling(50).std()
        }).fillna(0)
        
        # Fit Isolation Forest
        contamination = kwargs.get('contamination', 0.1)
        clf = IsolationForest(
            n_estimators=kwargs.get('n_estimators', 100),
            contamination=contamination,
            random_state=42
        )
        
        predictions = clf.fit_predict(df_features.values)
        alarms = (predictions == -1).astype(int)
        
        # Metrics
        prec, rec, f1 = MetricsCalculator.point_metrics(alarms, self.labels, tolerance=50)
        
        self.results['isolation_forest'] = {
            'alarms': alarms,
            'precision': prec,
            'recall': rec,
            'f1': f1
        }
        
        print(f"Isolation Forest Results:")
        print(f"  Precision: {prec:.4f}")
        print(f"  Recall:    {rec:.4f}")
        print(f"  F1-Score:  {f1:.4f}")
        
        return alarms
    
    def run_autoencoder(self, **kwargs):
        """Run Autoencoder-based anomaly detection."""
        if not TENSORFLOW_AVAILABLE:
            print("\nSkipping Autoencoder (TensorFlow not available)")
            return None
        
        print("\n" + "="*70)
        print("RUNNING AUTOENCODER")
        print("="*70)
        
        # Prepare data
        signal_df = pd.DataFrame({'signal': self.signal})
        
        # Create windows
        window_size = kwargs.get('window_size', 50)
        windows = []
        for i in range(0, len(signal_df) - window_size + 1, 1):
            windows.append(signal_df['signal'].iloc[i:i+window_size].values)
        
        X = np.array(windows).reshape(-1, window_size, 1)
        
        # Split normal data for training
        normal_end = len(self.signal) // 5
        X_train = X[:normal_end]
        
        # Build autoencoder
        input_dim = window_size
        input_layer = keras.Input(shape=(input_dim, 1))
        
        # Encoder
        encoded = keras.layers.Conv1D(32, 3, activation='relu', padding='same')(input_layer)
        encoded = keras.layers.MaxPooling1D(2)(encoded)
        encoded = keras.layers.Conv1D(16, 3, activation='relu', padding='same')(encoded)
        encoded = keras.layers.MaxPooling1D(2)(encoded)
        encoded = keras.layers.Flatten()(encoded)
        encoded = keras.layers.Dense(32, activation='relu')(encoded)
        
        # Decoder
        decoded = keras.layers.Dense(64, activation='relu')(encoded)
        decoded = keras.layers.Reshape((4, 16))(decoded)
        decoded = keras.layers.UpSampling1D(2)(decoded)
        decoded = keras.layers.Conv1D(16, 3, activation='relu', padding='same')(decoded)
        decoded = keras.layers.UpSampling1D(2)(decoded)
        decoded = keras.layers.Conv1D(1, 3, activation='linear', padding='same')(decoded)
        
        # Flatten to match input
        decoded = keras.layers.Flatten()(decoded)
        
        autoencoder = keras.Model(input_layer, decoded)
        autoencoder.compile(optimizer='adam', loss='mse')
        
        # Train on normal data
        X_train_flat = X_train.reshape(X_train.shape[0], X_train.shape[1])
        X_flat = X.reshape(X.shape[0], X.shape[1])
        
        autoencoder.fit(
            X_train_flat, X_train_flat,
            epochs=kwargs.get('epochs', 50),
            batch_size=32,
            validation_split=0.1,
            verbose=0
        )
        
        # Compute reconstruction error
        reconstructions = autoencoder.predict(X_flat, verbose=0)
        mse = np.mean(np.power(X_flat - reconstructions, 2), axis=1)
        
        # Threshold (95th percentile of normal reconstruction error)
        threshold = np.percentile(mse[:normal_end], 95)
        
        # Alarms (map back to original signal length)
        alarms_full = np.zeros(len(self.signal))
        for i, mse_val in enumerate(mse):
            if mse_val > threshold:
                start = i
                end = min(i + window_size, len(alarms_full))
                alarms_full[start:end] = 1
        
        # Metrics
        prec, rec, f1 = MetricsCalculator.point_metrics(alarms_full, self.labels, tolerance=50)
        
        self.results['autoencoder'] = {
            'alarms': alarms_full,
            'precision': prec,
            'recall': rec,
            'f1': f1
        }
        
        print(f"Autoencoder Results:")
        print(f"  Precision: {prec:.4f}")
        print(f"  Recall:    {rec:.4f}")
        print(f"  F1-Score:  {f1:.4f}")
        
        return alarms_full
    
    def plot_results(self):
        """Generate comprehensive visualization plots."""
        print("\n" + "="*70)
        print("GENERATING VISUALIZATION PLOTS")
        print("="*70)
        
        # Plot 1: Full overview
        self._plot_full_overview()
        
        # Plot 2: Zoom on gradual drift
        self._plot_gradual_drift_zoom()
        
        # Plot 3: Zoom on cyber-attack
        self._plot_cyber_attack_zoom()
        
        # Plot 4: Method comparison
        self._plot_method_comparison()
        
        # Plot 5: Hurst evolution
        self._plot_hurst_evolution()
        
        print(f"\nPlots saved to: {self.output_dir}")
    
    def _plot_full_overview(self):
        """Full overview plot showing signal, H(t), alarms."""
        fig = plt.figure(figsize=(16, 12))
        gs = GridSpec(4, 1, height_ratios=[2, 1, 1, 1], hspace=0.3)
        
        # Signal + Ground truth
        ax1 = fig.add_subplot(gs[0])
        ax1.plot(self.signal, 'b-', linewidth=0.5, alpha=0.7, label='Signal')
        ax1.fill_between(range(len(self.labels)), self.signal.min(), self.signal.max(),
                        where=self.labels==1, alpha=0.3, color='red', label='Anomaly')
        ax1.set_ylabel('Signal Value')
        ax1.set_title('WADI Dataset - Full Overview (Gradual Drift + Cyber-Attack)')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Hurst exponent
        ax2 = fig.add_subplot(gs[1])
        if 'double_control' in self.results:
            hurst_series = self.results['double_control']['details']['hurst_series']
            ax2.plot(hurst_series.index, hurst_series.values, 'g-', linewidth=1, label='H(t)')
            ax2.axhline(y=0.5, color='k', linestyle='--', alpha=0.5, label='H=0.5 (random)')
        ax2.set_ylabel('Hurst Exponent')
        ax2.set_title('Time-Varying Hurst Exponent')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # Detection levels
        ax3 = fig.add_subplot(gs[2])
        if 'double_control' in self.results:
            details = self.results['double_control']['details']
            ax3.plot(details['level0'], 'y-', linewidth=0.5, alpha=0.7, label='Level 0 (Pre-alarm)')
            ax3.plot(details['level1'], 'orange', linewidth=0.5, alpha=0.7, label='Level 1 (Local)')
            ax3.plot(details['level2'], 'm-', linewidth=0.5, alpha=0.7, label='Level 2 (Fluctuation)')
        ax3.set_ylabel('Alarms')
        ax3.set_title('Detection Levels')
        ax3.legend()
        ax3.set_ylim(-0.1, 1.1)
        ax3.grid(True, alpha=0.3)
        
        # Final comparison
        ax4 = fig.add_subplot(gs[3])
        for method, color in [('double_control', 'blue'), ('3sigma', 'red'), 
                              ('isolation_forest', 'green'), ('autoencoder', 'purple')]:
            if method in self.results:
                ax4.plot(self.results[method]['alarms'], color=color, linewidth=0.5, 
                        alpha=0.7, label=f'{method} (F1={self.results[method]["f1"]:.3f})')
        ax4.set_ylabel('Alarms')
        ax4.set_title('Method Comparison')
        ax4.legend()
        ax4.set_ylim(-0.1, 1.1)
        ax4.grid(True, alpha=0.3)
        
        plt.savefig(os.path.join(self.output_dir, 'full_overview.png'), dpi=150, bbox_inches='tight')
        plt.close()
        print("  Saved: full_overview.png")
    
    def _plot_gradual_drift_zoom(self):
        """Zoom in on gradual drift region."""
        if not np.any(self.labels):
            return
        
        # Find gradual drift start (first anomaly)
        drift_start = np.where(self.labels == 1)[0][0]
        
        # Zoom window: 500 points before to 1000 points after drift start
        zoom_start = max(0, drift_start - 500)
        zoom_end = min(len(self.signal), drift_start + 1000)
        
        fig, axes = plt.subplots(3, 1, figsize=(14, 10), sharex=True)
        
        # Signal
        axes[0].plot(range(zoom_start, zoom_end), self.signal[zoom_start:zoom_end], 
                    'b-', linewidth=0.8)
        axes[0].axvline(x=drift_start, color='r', linestyle='--', label='Drift Start')
        axes[0].set_ylabel('Signal Value')
        axes[0].set_title(f'Zoom on Gradual Drift Region (Start: {drift_start})')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        
        # Hurst exponent
        axes[1].axvline(x=drift_start, color='r', linestyle='--', label='Drift Start')
        if 'double_control' in self.results:
            hurst_series = self.results['double_control']['details']['hurst_series']
            mask = (hurst_series.index >= zoom_start) & (hurst_series.index < zoom_end)
            axes[1].plot(hurst_series.index[mask], hurst_series.values[mask], 
                        'g-', linewidth=1.5)
        axes[1].set_ylabel('H(t)')
        axes[1].set_title('Hurst Exponent')
        axes[1].grid(True, alpha=0.3)
        
        # Alarms
        for method, color in [('double_control', 'blue'), ('3sigma', 'red'), 
                              ('isolation_forest', 'green')]:
            if method in self.results:
                alarms = self.results[method]['alarms'][zoom_start:zoom_end]
                axes[2].plot(range(zoom_start, zoom_end), alarms, color=color, 
                           linewidth=0.8, alpha=0.7, label=method)
        axes[2].axvline(x=drift_start, color='r', linestyle='--', label='Drift Start')
        axes[2].set_ylabel('Alarms')
        axes[2].set_xlabel('Time Index')
        axes[2].legend()
        axes[2].set_ylim(-0.1, 1.1)
        axes[2].grid(True, alpha=0.3)
        
        plt.savefig(os.path.join(self.output_dir, 'gradual_drift_zoom.png'), dpi=150, bbox_inches='tight')
        plt.close()
        print("  Saved: gradual_drift_zoom.png")
    
    def _plot_cyber_attack_zoom(self):
        """Zoom in on cyber-attack region."""
        if not np.any(self.labels):
            return
        
        # Find cyber-attack (sudden change after drift)
        # Look for sharp transition in labels or signal
        for i in range(len(self.labels) // 2, len(self.labels) - 100):
            if self.labels[i] == 1:
                # Check if signal changes suddenly
                if i > 0 and abs(self.signal[i] - self.signal[i-50]) > 3 * np.std(self.signal[:1000]):
                    attack_start = i
                    break
        else:
            # Fallback: use middle of anomaly region
            anomaly_indices = np.where(self.labels == 1)[0]
            if len(anomaly_indices) > 1000:
                attack_start = anomaly_indices[1000]
            else:
                return
        
        # Zoom window
        zoom_start = max(0, attack_start - 300)
        zoom_end = min(len(self.signal), attack_start + 500)
        
        fig, axes = plt.subplots(3, 1, figsize=(14, 10), sharex=True)
        
        # Signal
        axes[0].plot(range(zoom_start, zoom_end), self.signal[zoom_start:zoom_end], 
                    'b-', linewidth=0.8)
        axes[0].axvline(x=attack_start, color='r', linestyle='--', label='Cyber-Attack')
        axes[0].set_ylabel('Signal Value')
        axes[0].set_title(f'Zoom on Cyber-Attack Region (Start: {attack_start})')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        
        # Hurst exponent
        axes[1].axvline(x=attack_start, color='r', linestyle='--', label='Cyber-Attack')
        if 'double_control' in self.results:
            hurst_series = self.results['double_control']['details']['hurst_series']
            mask = (hurst_series.index >= zoom_start) & (hurst_series.index < zoom_end)
            axes[1].plot(hurst_series.index[mask], hurst_series.values[mask], 
                        'g-', linewidth=1.5)
        axes[1].set_ylabel('H(t)')
        axes[1].set_title('Hurst Exponent')
        axes[1].grid(True, alpha=0.3)
        
        # Alarms
        for method, color in [('double_control', 'blue'), ('3sigma', 'red'), 
                              ('isolation_forest', 'green')]:
            if method in self.results:
                alarms = self.results[method]['alarms'][zoom_start:zoom_end]
                axes[2].plot(range(zoom_start, zoom_end), alarms, color=color, 
                           linewidth=0.8, alpha=0.7, label=method)
        axes[2].axvline(x=attack_start, color='r', linestyle='--', label='Cyber-Attack')
        axes[2].set_ylabel('Alarms')
        axes[2].set_xlabel('Time Index')
        axes[2].legend()
        axes[2].set_ylim(-0.1, 1.1)
        axes[2].grid(True, alpha=0.3)
        
        plt.savefig(os.path.join(self.output_dir, 'cyber_attack_zoom.png'), dpi=150, bbox_inches='tight')
        plt.close()
        print("  Saved: cyber_attack_zoom.png")
    
    def _plot_method_comparison(self):
        """Bar chart comparing F1-scores."""
        fig, ax = plt.subplots(figsize=(10, 6))
        
        methods = []
        f1_scores = []
        colors = []
        
        for method, color in [('double_control', 'blue'), ('3sigma', 'red'), 
                              ('isolation_forest', 'green'), ('autoencoder', 'purple')]:
            if method in self.results:
                methods.append(method.replace('_', '\n'))
                f1_scores.append(self.results[method]['f1'])
                colors.append(color)
        
        bars = ax.bar(methods, f1_scores, color=colors, alpha=0.7, edgecolor='black')
        
        # Add value labels
        for bar, f1 in zip(bars, f1_scores):
            ax.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.01,
                   f'{f1:.3f}', ha='center', va='bottom', fontweight='bold')
        
        ax.set_ylabel('F1-Score')
        ax.set_title('Method Comparison - WADI Dataset')
        ax.set_ylim(0, 1.1)
        ax.grid(True, alpha=0.3, axis='y')
        
        plt.savefig(os.path.join(self.output_dir, 'method_comparison.png'), 
                   dpi=150, bbox_inches='tight')
        plt.close()
        print("  Saved: method_comparison.png")
    
    def _plot_hurst_evolution(self):
        """Plot Hurst exponent evolution and its significance."""
        if 'double_control' not in self.results:
            return
        
        fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)
        
        # Signal
        axes[0].plot(self.signal, 'b-', linewidth=0.5, alpha=0.7)
        axes[0].fill_between(range(len(self.labels)), self.signal.min(), self.signal.max(),
                            where=self.labels==1, alpha=0.3, color='red')
        axes[0].set_ylabel('Signal Value')
        axes[0].set_title('WADI Signal')
        axes[0].grid(True, alpha=0.3)
        
        # Hurst exponent
        hurst_series = self.results['double_control']['details']['hurst_series']
        axes[1].plot(hurst_series.index, hurst_series.values, 'g-', linewidth=1.5, label='H(t)')
        axes[1].axhline(y=0.5, color='k', linestyle='--', alpha=0.5, label='H=0.5 (random walk)')
        axes[1].axhline(y=0.7, color='orange', linestyle=':', alpha=0.5, label='H=0.7 (strong persistence)')
        axes[1].fill_between(range(len(self.labels)), 0, 1,
                            where=self.labels==1, alpha=0.3, color='red', label='Anomaly')
        axes[1].set_ylabel('Hurst Exponent')
        axes[1].set_xlabel('Time Index')
        axes[1].set_title('Hurst Exponent Evolution')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)
        
        plt.savefig(os.path.join(self.output_dir, 'hurst_evolution.png'), dpi=150, bbox_inches='tight')
        plt.close()
        print("  Saved: hurst_evolution.png")
    
    def save_results(self):
        """Save results to CSV and summary."""
        print("\n" + "="*70)
        print("SAVING RESULTS")
        print("="*70)
        
        # Summary table
        summary = []
        for method, res in self.results.items():
            summary.append({
                'Method': method,
                'Precision': res['precision'],
                'Recall': res['recall'],
                'F1-Score': res['f1'],
                'Lead_Time_Gradual': res.get('lead_time', None),
                'Lead_Time_Cyber': res.get('lead_time_cyber_attack', None)
            })
        
        df_summary = pd.DataFrame(summary)
        df_summary.to_csv(os.path.join(self.output_dir, 'results_summary.csv'), index=False)
        
        print(df_summary.to_string(index=False))
        print(f"\nResults saved to: {os.path.join(self.output_dir, 'results_summary.csv')}")
        
        return df_summary
    
    def run_full_experiment(self, **kwargs):
        """Run complete experiment pipeline."""
        print("\n" + "#"*70)
        print("# WADI DATASET EXPERIMENT")
        print("# Double Control Method with Fractal Correction")
        print("# Focus: Gradual Drift + Cyber-Attacks")
        print("#"*70 + "\n")
        
        # Load data
        self.load_data()
        
        # Run methods
        self.run_double_control(**kwargs)
        self.run_sigma_method()
        self.run_isolation_forest()
        self.run_autoencoder()
        
        # Visualize and save
        self.plot_results()
        df_summary = self.save_results()
        
        print("\n" + "#"*70)
        print("# EXPERIMENT COMPLETE")
        print("#"*70)
        
        return df_summary


if __name__ == "__main__":
    # Run experiment
    experiment = WADIExperiment(
        data_dir="data/wadi",
        output_dir="plots/wadi_results"
    )
    
    # Run with default parameters
    df_results = experiment.run_full_experiment(
        window_size=200,
        hurst_step=50,
        k=3.0,
        voting_mode='majority'
    )
    
    print("\nExperiment finished! Check plots/wadi_results/ for outputs.")
