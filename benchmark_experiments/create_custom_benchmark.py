"""
Create Custom Synthetic Benchmark
Створення власного синтетичного бенчмарку

Generates a comprehensive synthetic benchmark with:
- 5-10 synthetic sensors (temperature, pressure, flow rate, etc.)
- Different LRD levels (H from 0.55 to 0.85)
- Gradual drift of varying intensity and duration
- Additional noise types (white, pink, fractal)
- Clear ground-truth labels with drift start times

Output: CSV + JSON with labels

Author: Середюк О.Є., Труфан М.М.
Date: 10 квітня 2026
"""
"""
Create Custom Synthetic Benchmark
Створення власного синтетичного бенчмарку

Generates a comprehensive synthetic benchmark with:
- 5-10 synthetic sensors (temperature, pressure, flow rate, etc.)
- Different LRD levels (H from 0.55 to 0.85)
- Gradual drift of varying intensity and duration
- Additional noise types (white, pink, fractal, random_walk)
- Clear ground-truth labels with drift start times

Output: CSV + JSON with labels

Author: Середюк О.Є., Труфан М.М.
Date: 10 квітня 2026
"""

import numpy as np
import pandas as pd
import json
import os
from pathlib import Path
from scipy import signal as scipy_signal
import warnings
warnings.filterwarnings('ignore')


class FractionalBrownianMotion:
    """
    Generate fractional Brownian motion (fBm) samples.
    Used to create signals with specific Hurst exponents.
    """

    @staticmethod
    def hosking_method(N, hurst, rng=None):
        """
        Generate fBm using Hosking's method.

        Parameters:
        -----------
        N : int
            Number of samples
        hurst : float
            Hurst exponent (0 < H < 1)
        rng : np.random.Generator, optional
            Controlled random generator for reproducibility

        Returns:
        --------
        fbm : np.ndarray
            Fractional Brownian motion sample
        """
        if hurst <= 0 or hurst >= 1:
            raise ValueError("Hurst exponent must be between 0 and 1")

        rng = np.random.default_rng() if rng is None else rng

        # Generate fractional Gaussian noise
        fgn = np.zeros(N)
        fgn[0] = rng.standard_normal()

        # Correlation structure
        gamma = np.zeros(N)
        gamma[0] = 1
        for k in range(1, N):
            gamma[k] = 0.5 * ((k + 1)**(2*hurst) - 2*k**(2*hurst) + (k - 1)**(2*hurst))

        # Generate correlated noise using Cholesky decomposition (simplified)
        for i in range(1, N):
            # Compute partial autocorrelation
            phi = np.zeros(i)
            if i == 1:
                phi[0] = gamma[1] / gamma[0]
            else:
                # Yule-Walker equations (simplified)
                for j in range(i):
                    phi[j] = gamma[i - j] / gamma[0]

            # Update fGN
            innov_var = max(0.0, 1.0 - np.sum(phi**2))
            fgn[i] = np.sum(phi * fgn[:i][::-1]) + np.sqrt(innov_var) * rng.standard_normal()

        # Integrate to get fBm
        fbm = np.cumsum(fgn)

        return fbm

    @staticmethod
    def DaviesHarte_method(N, hurst, rng=None):
        """
        Generate fBm using Davies-Harte method (more efficient).
        Uses FFT-based approach.

        Parameters:
        -----------
        N : int
            Number of samples
        hurst : float
            Hurst exponent (0 < H < 1)
        rng : np.random.Generator, optional
            Controlled random generator for reproducibility

        Returns:
        --------
        fbm : np.ndarray
            Fractional Brownian motion sample
        """
        if hurst <= 0 or hurst >= 1:
            raise ValueError("Hurst exponent must be between 0 and 1")

        rng = np.random.default_rng() if rng is None else rng

        # Power spectral density for fBm
        M = 2 * N
        k = np.arange(M)

        # Spectral density
        S = np.zeros(M)
        S[1:] = 0.5 * (1 / (np.abs(np.sin(np.pi * k[1:] / M))**(2*hurst + 1)))
        S[0] = 0

        # Generate complex Gaussian sequence
        Z = np.zeros(M, dtype=complex)
        for i in range(1, M):
            if i < M // 2:
                real_part = rng.standard_normal()
                imag_part = rng.standard_normal()
                Z[i] = (real_part + 1j * imag_part) / np.sqrt(2)
            elif i == M // 2:
                Z[i] = rng.standard_normal()
            else:
                Z[i] = np.conj(Z[M - i])

        # Apply spectral density
        W = np.sqrt(S) * Z

        # Inverse FFT
        w = np.fft.ifft(W).real

        # Extract fBm
        fbm = np.cumsum(w[:N])

        return fbm


class NoiseGenerator:
    """Generate different types of noise."""

    @staticmethod
    def white_noise(N, amplitude=1.0, rng=None):
        """White noise (uncorrelated)."""
        rng = np.random.default_rng() if rng is None else rng
        return amplitude * rng.standard_normal(N)

    @staticmethod
    def pink_noise(N, amplitude=1.0, rng=None):
        """
        Pink noise (1/f noise, H ≈ 0.5).
        Power spectral density ~ 1/f.
        """
        rng = np.random.default_rng() if rng is None else rng
        phases = rng.uniform(0, 2*np.pi, N)
        frequencies = np.arange(1, N + 1)

        # 1/f amplitude spectrum
        amplitudes = amplitude / np.sqrt(frequencies)

        # Synthesize signal
        t = np.arange(N)
        signal = np.zeros(N)
        for k in range(N):
            signal += amplitudes[k] * np.sin(2 * np.pi * frequencies[k] * t / N + phases[k])

        return signal

    @staticmethod
    def fractal_noise(N, hurst=0.7, amplitude=1.0, rng=None):
        """
        Fractal noise with specified Hurst exponent.
        """
        fbm = FractionalBrownianMotion.DaviesHarte_method(N, hurst, rng=rng)
        return amplitude * fbm

    @staticmethod
    def random_walk_noise(N, amplitude=1.0, rng=None):
        """
        Random walk (I(1), H=0.5) for spurious-trend / random-walk trap testing.
        """
        rng = np.random.default_rng() if rng is None else rng
        rw = np.cumsum(amplitude * rng.standard_normal(N))
        return rw - rw[0]


class AnomalyGenerator:
    """Generate different types of anomalies."""

    @staticmethod
    def gradual_drift(N, start_idx, drift_rate=0.01, drift_type='linear'):
        """
        Add gradual drift starting at start_idx.

        Parameters:
        -----------
        N : int
            Total signal length
        start_idx : int
            Index where drift begins
        drift_rate : float
            Rate of drift
        drift_type : str
            'linear', 'quadratic', 'exponential'

        Returns:
        --------
        drift_signal : np.ndarray
            Drift component to add
        labels : np.ndarray
            Binary labels (0=normal, 1=anomalous)
        """
        drift_signal = np.zeros(N)
        labels = np.zeros(N)

        drift_length = N - start_idx
        t = np.linspace(0, 1, drift_length)

        if drift_type == 'linear':
            drift = drift_rate * drift_length * t
        elif drift_type == 'quadratic':
            drift = drift_rate * drift_length * t**2
        elif drift_type == 'exponential':
            drift = drift_rate * drift_length * (np.exp(3 * t) - 1) / (np.exp(3) - 1)
        else:
            drift = drift_rate * drift_length * t

        drift_signal[start_idx:] = drift
        labels[start_idx:] = 1

        return drift_signal, labels

    @staticmethod
    def sudden_shift(N, start_idx, magnitude=5.0):
        """
        Add sudden shift (step change).
        """
        shift_signal = np.zeros(N)
        labels = np.zeros(N)

        shift_signal[start_idx:] = magnitude
        labels[start_idx:] = 1

        return shift_signal, labels

    @staticmethod
    def oscillation_anomaly(N, start_idx, amplitude=3.0, frequency=0.1):
        """
        Add anomalous oscillations.
        """
        osc_signal = np.zeros(N)
        labels = np.zeros(N)

        t = np.arange(start_idx, N)
        osc = amplitude * np.sin(2 * np.pi * frequency * t)

        osc_signal[start_idx:] = osc
        labels[start_idx:] = 1

        return osc_signal, labels

    @staticmethod
    def variance_increase(N, start_idx, factor=3.0):
        """
        Increase signal variance.
        """
        labels = np.zeros(N)
        labels[start_idx:] = 1

        return labels  # Variance change applied multiplicatively


class CustomBenchmarkGenerator:
    """
    Generate comprehensive custom benchmark dataset.
    """

    def __init__(self, output_dir="data/custom_benchmark", seed=2026):
        self.output_dir = output_dir
        self.seed = int(seed)
        self.rng = np.random.default_rng(self.seed)
        os.makedirs(output_dir, exist_ok=True)

        self.signals = {}
        self.labels = None
        self.metadata = {}

    def generate_sensor(self, name, N, hurst, base_frequency=0.01,
                        amplitude=1.0, noise_type='fractal',
                        add_seasonal=True):
        """
        Generate a single synthetic sensor signal.

        Parameters:
        -----------
        name : str
            Sensor name
        N : int
            Signal length
        hurst : float
            Hurst exponent for LRD
        base_frequency : float
            Base oscillation frequency
        amplitude : float
            Signal amplitude
        noise_type : str
            'fractal', 'white', 'pink', 'random_walk'
        add_seasonal : bool
            Add seasonal patterns

        Returns:
        --------
        signal : np.ndarray
        """
        print(f"Generating sensor '{name}' (H={hurst:.2f}, {noise_type} noise)...")

        if noise_type == 'random_walk':
            return NoiseGenerator.random_walk_noise(N, amplitude=amplitude * 0.3, rng=self.rng)

        # Base signal (periodic components)
        t = np.arange(N)
        base = (amplitude * np.sin(2 * np.pi * base_frequency * t) +
                0.5 * amplitude * np.sin(2 * np.pi * base_frequency * 3 * t) +
                0.3 * amplitude * np.cos(2 * np.pi * base_frequency * 0.5 * t))

        # Add noise based on type
        if noise_type == 'fractal':
            noise = NoiseGenerator.fractal_noise(N, hurst=hurst, amplitude=amplitude * 0.3, rng=self.rng)
        elif noise_type == 'white':
            noise = NoiseGenerator.white_noise(N, amplitude=amplitude * 0.3, rng=self.rng)
        elif noise_type == 'pink':
            noise = NoiseGenerator.pink_noise(N, amplitude=amplitude * 0.3, rng=self.rng)
        else:
            noise = np.zeros(N)

        # Combine
        signal = base + noise

        # Add seasonal component if requested
        if add_seasonal:
            seasonal = 0.2 * amplitude * np.sin(2 * np.pi * base_frequency * 0.1 * t)
            signal += seasonal

        return signal

    def add_anomalies(self, signal, anomaly_configs):
        """
        Add anomalies to a signal.

        Parameters:
        -----------
        signal : np.ndarray
            Base signal
        anomaly_configs : list
            List of anomaly configurations

        Returns:
        --------
        signal_anomalous : np.ndarray
            Signal with anomalies
        labels : np.ndarray
            Ground-truth labels
        """
        N = len(signal)
        signal_anomalous = signal.copy()
        labels = np.zeros(N)

        for config in anomaly_configs:
            anomaly_type = config['type']
            start_idx = config['start']

            if anomaly_type == 'gradual_drift':
                drift_rate = config.get('drift_rate', 0.01)
                drift_type = config.get('drift_type', 'quadratic')

                drift, labels_drift = AnomalyGenerator.gradual_drift(
                    N, start_idx, drift_rate, drift_type
                )
                signal_anomalous += drift
                labels = np.maximum(labels, labels_drift)

            elif anomaly_type == 'sudden_shift':
                magnitude = config.get('magnitude', 5.0)

                shift, labels_shift = AnomalyGenerator.sudden_shift(
                    N, start_idx, magnitude
                )
                signal_anomalous += shift
                labels = np.maximum(labels, labels_shift)

            elif anomaly_type == 'oscillation':
                amplitude = config.get('amplitude', 3.0)
                frequency = config.get('frequency', 0.1)

                osc, labels_osc = AnomalyGenerator.oscillation_anomaly(
                    N, start_idx, amplitude, frequency
                )
                signal_anomalous += osc
                labels = np.maximum(labels, labels_osc)

            elif anomaly_type == 'variance_increase':
                factor = config.get('factor', 3.0)
                labels_var = AnomalyGenerator.variance_increase(
                    N, start_idx, factor
                )

                # Apply variance increase
                normal_std = np.std(signal[:start_idx])
                noise = normal_std * (factor - 1) * self.rng.standard_normal(N - start_idx)
                signal_anomalous[start_idx:] += noise
                labels = np.maximum(labels, labels_var)

        return signal_anomalous, labels

    def generate_benchmark(self, config_file=None):
        """
        Generate complete benchmark dataset.

        Parameters:
        -----------
        config_file : str
            Path to configuration JSON file (optional)
        """
        print("="*70)
        print("GENERATING CUSTOM SYNTHETIC BENCHMARK")
        print("="*70)

        if config_file and os.path.exists(config_file):
            # Load configuration
            with open(config_file, 'r') as f:
                config = json.load(f)
        else:
            # Use default configuration
            config = self._get_default_config()

        N = config['signal_length']
        sensors = config['sensors']
        anomaly_plan = config['anomaly_plan']

        # Generate each sensor
        all_signals = {}
        all_labels = np.zeros(N)

        for sensor_config in sensors:
            name = sensor_config['name']

            # Generate base signal
            signal = self.generate_sensor(
                name=name,
                N=N,
                hurst=sensor_config['hurst'],
                base_frequency=sensor_config.get('base_frequency', 0.01),
                amplitude=sensor_config.get('amplitude', 1.0),
                noise_type=sensor_config.get('noise_type', 'fractal'),
                add_seasonal=sensor_config.get('add_seasonal', True)
            )

            # Add anomalies (виправлено: безпечна перевірка списку цільових сенсорів)
            sensor_anomalies = [
                a for a in anomaly_plan
                if name in a.get('sensors', [])
            ]

            if sensor_anomalies:
                signal, labels = self.add_anomalies(signal, sensor_anomalies)
                all_labels = np.maximum(all_labels, labels)

            all_signals[name] = signal

        # Store results
        self.signals = all_signals
        self.labels = all_labels
        self.metadata = {
            'seed': self.seed,
            'data_origin': 'synthetic',
            'signal_length': N,
            'num_sensors': len(sensors),
            'sensors': sensors,
            'anomaly_plan': anomaly_plan,
            'anomaly_rate': float(np.mean(all_labels)),
            'anomaly_indices': np.where(all_labels == 1)[0].tolist()
        }

        print(f"\nBenchmark generated:")
        print(f"  Signal length: {N}")
        print(f"  Number of sensors: {len(sensors)}")
        print(f"  Anomaly rate: {np.mean(all_labels):.4f}")

        return all_signals, all_labels

    def _get_default_config(self):
        """Get default benchmark configuration."""
        return {
            'signal_length': 10000,
            'sensors': [
                {
                    'name': 'Temperature_1',
                    'hurst': 0.75,
                    'base_frequency': 0.005,
                    'amplitude': 50.0,
                    'noise_type': 'fractal',
                    'add_seasonal': True
                },
                {
                    'name': 'Temperature_2',
                    'hurst': 0.70,
                    'base_frequency': 0.008,
                    'amplitude': 45.0,
                    'noise_type': 'fractal',
                    'add_seasonal': True
                },
                {
                    'name': 'Pressure_1',
                    'hurst': 0.65,
                    'base_frequency': 0.01,
                    'amplitude': 100.0,
                    'noise_type': 'fractal',
                    'add_seasonal': False
                },
                {
                    'name': 'Pressure_2',
                    'hurst': 0.80,
                    'base_frequency': 0.007,
                    'amplitude': 95.0,
                    'noise_type': 'fractal',
                    'add_seasonal': True
                },
                {
                    'name': 'Flow_Rate_1',
                    'hurst': 0.60,
                    'base_frequency': 0.015,
                    'amplitude': 30.0,
                    'noise_type': 'fractal',
                    'add_seasonal': False
                },
                {
                    'name': 'Flow_Rate_2',
                    'hurst': 0.55,
                    'base_frequency': 0.012,
                    'amplitude': 28.0,
                    'noise_type': 'white',
                    'add_seasonal': False
                },
                {
                    'name': 'Level_1',
                    'hurst': 0.85,
                    'base_frequency': 0.003,
                    'amplitude': 5.0,
                    'noise_type': 'fractal',
                    'add_seasonal': True
                },
                {
                    'name': 'pH',
                    'hurst': 0.58,
                    'base_frequency': 0.02,
                    'amplitude': 7.0,
                    'noise_type': 'pink',
                    'add_seasonal': False
                },
                {
                    'name': 'RW_Control',
                    'hurst': 0.50,
                    'base_frequency': 0.01,
                    'amplitude': 10.0,
                    'noise_type': 'random_walk',
                    'add_seasonal': False
                }
            ],
            'anomaly_plan': [
                {
                    'type': 'gradual_drift',
                    'start': 6000,
                    'drift_rate': 0.005,
                    'drift_type': 'quadratic',
                    'sensors': ['Temperature_1', 'Temperature_2']
                },
                {
                    'type': 'gradual_drift',
                    'start': 6500,
                    'drift_rate': 0.008,
                    'drift_type': 'exponential',
                    'sensors': ['Pressure_1']
                },
                {
                    'type': 'sudden_shift',
                    'start': 7500,
                    'magnitude': 15.0,
                    'sensors': ['Pressure_1', 'Pressure_2']
                },
                {
                    'type': 'oscillation',
                    'start': 8000,
                    'amplitude': 8.0,
                    'frequency': 0.05,
                    'sensors': ['Flow_Rate_1', 'Flow_Rate_2']
                },
                {
                    'type': 'variance_increase',
                    'start': 8500,
                    'factor': 4.0,
                    'sensors': ['Level_1', 'pH']
                }
            ]
        }

    def save_benchmark(self):
        """Save benchmark to CSV and JSON."""
        print("\n" + "="*70)
        print("SAVING BENCHMARK DATASET")
        print("="*70)

        # Create DataFrame
        df = pd.DataFrame(self.signals)
        df['Label'] = self.labels

        # Save CSV
        csv_path = os.path.join(self.output_dir, 'custom_benchmark.csv')
        df.to_csv(csv_path, index=False)
        print(f"CSV saved: {csv_path}")

        # Save metadata
        metadata_path = os.path.join(self.output_dir, 'metadata.json')
        with open(metadata_path, 'w') as f:
            json.dump(self.metadata, f, indent=2)
        print(f"Metadata saved: {metadata_path}")

        # Save anomaly plan (for reference)
        anomaly_plan_path = os.path.join(self.output_dir, 'anomaly_plan.json')
        with open(anomaly_plan_path, 'w') as f:
            json.dump(self.metadata['anomaly_plan'], f, indent=2)
        print(f"Anomaly plan saved: {anomaly_plan_path}")

        # Print summary
        print(f"\nDataset Summary:")
        print(f"  Total samples: {len(df)}")
        print(f"  Sensors: {list(self.signals.keys())}")
        print(f"  Anomaly rate: {self.metadata['anomaly_rate']:.4f}")

        return csv_path, metadata_path

    def plot_benchmark(self, output_path=None):
        """Visualize benchmark dataset."""
        import matplotlib.pyplot as plt
        from matplotlib.gridspec import GridSpec

        print("\n" + "="*70)
        print("GENERATING BENCHMARK VISUALIZATION")
        print("="*70)

        n_sensors = len(self.signals)
        fig = plt.figure(figsize=(16, 2 * n_sensors))
        gs = GridSpec(n_sensors + 1, 1, height_ratios=[1] * n_sensors + [0.5], hspace=0.4)

        # Plot each sensor
        for i, (name, signal) in enumerate(self.signals.items()):
            ax = fig.add_subplot(gs[i])

            # Signal
            ax.plot(signal, 'b-', linewidth=0.5, alpha=0.7, label=name)

            # Highlight anomaly regions
            if self.labels is not None:
                ax.fill_between(range(len(self.labels)), signal.min(), signal.max(),
                              where=self.labels==1, alpha=0.3, color='red', label='Anomaly')

            ax.set_ylabel('Value')
            ax.set_title(name)
            ax.legend(loc='upper right', fontsize=8)
            ax.grid(True, alpha=0.3)

        # Labels overview
        ax_labels = fig.add_subplot(gs[-1])
        ax_labels.fill_between(range(len(self.labels)), 0, 1,
                              where=self.labels==1, alpha=0.5, color='red')
        ax_labels.set_ylabel('Anomaly')
        ax_labels.set_xlabel('Time Index')
        ax_labels.set_title('Ground-Truth Labels')
        ax_labels.set_ylim(-0.1, 1.1)
        ax_labels.grid(True, alpha=0.3)

        if output_path is None:
            output_path = os.path.join(self.output_dir, 'benchmark_overview.png')

        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"Visualization saved: {output_path}")


if __name__ == "__main__":
    # Generate benchmark
    generator = CustomBenchmarkGenerator(output_dir="data/custom_benchmark", seed=2026)

    # Generate with default config
    signals, labels = generator.generate_benchmark()

    # Save
    generator.save_benchmark()

    # Visualize
    generator.plot_benchmark()

    print("\nCustom benchmark generation complete!")
    print("Files created in: data/custom_benchmark/")