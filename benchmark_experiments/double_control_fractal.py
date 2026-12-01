"""
Double Control Method with Fractal Correction
Метод подвійного контролю з фрактальною корекцією

Implementation of the three-level anomaly detection system:
- Level 0 (Pre-alarm): ΔH(t) + CUSUM on H(t)
- Level 1 (Local): Fractal threshold exceedance
- Level 2 (Fluctuation): F(n) deviation from n^H

Author: Середюк О.Є., Труфан М.М.
Date: 10 квітня 2026
"""

import numpy as np
import pandas as pd
from scipy import stats
import warnings
warnings.filterwarnings('ignore')


class DetrendedFluctuationAnalysis:
    """
    Full DFA implementation with configurable parameters.
    """
    
    def __init__(self, min_scale=4, max_scale=None, step=5, poly_order=1):
        self.min_scale = min_scale
        self.max_scale = max_scale
        self.step = step
        self.poly_order = poly_order
    
    def compute(self, signal, return_fit=False):
        """
        Compute DFA and estimate Hurst exponent.
        
        Parameters:
        -----------
        signal : np.ndarray
            Input time series
        return_fit : bool
            Whether to return fitting details
        
        Returns:
        --------
        scales, fluctuations, hurst, (fit_info)
        """
        signal = np.asarray(signal, dtype=float)
        N = len(signal)
        
        if self.max_scale is None:
            self.max_scale = N // 10
        
        # Cumulative sum of mean-centered signal
        mean_val = np.mean(signal)
        y = np.cumsum(signal - mean_val)
        
        scales = np.arange(self.min_scale, self.max_scale + 1, self.step)
        fluctuations = np.zeros(len(scales))
        
        for i, n in enumerate(scales):
            if n < self.min_scale:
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
                
                # Polynomial fit
                coeffs = np.polyfit(x, y_segment, self.poly_order)
                trend = np.polyval(coeffs, x)
                
                diff = y_segment - trend
                rms.append(np.sqrt(np.mean(diff**2)))
            
            fluctuations[i] = np.mean(rms)
        
        # Remove invalid values
        valid = ~np.isnan(fluctuations) & (fluctuations > 0)
        scales_valid = scales[valid]
        fluc_valid = fluctuations[valid]
        
        if len(scales_valid) < 2:
            if return_fit:
                return scales, fluctuations, 0.5, {'scales_valid': [], 'fluc_valid': []}
            return scales, fluctuations, 0.5
        
        # Linear fit in log-log space
        log_s = np.log(scales_valid)
        log_f = np.log(fluc_valid)
        
        coeffs = np.polyfit(log_s, log_f, 1)
        hurst_exp = coeffs[0]
        
        if return_fit:
            fit_info = {
                'scales_valid': scales_valid,
                'fluc_valid': fluc_valid,
                'log_s': log_s,
                'log_f': log_f,
                'slope': coeffs[0],
                'intercept': coeffs[1],
                'r_squared': np.corrcoef(log_s, log_f)[0, 1]**2
            }
            return scales, fluctuations, hurst_exp, fit_info
        
        return scales, fluctuations, hurst_exp


class SlidingWindowHurst:
    """
    Compute Hurst exponent using sliding windows.
    """
    
    def __init__(self, window_size=200, step=50, dfa_params=None):
        self.window_size = window_size
        self.step = step
        self.dfa = DetrendedFluctuationAnalysis(**(dfa_params or {}))
    
    def compute(self, signal):
        """
        Compute time-varying Hurst exponent H(t).
        
        Returns:
        --------
        hurst_series : pd.Series
            Time series of Hurst exponents with indices
        """
        signal = np.asarray(signal, dtype=float)
        N = len(signal)
        
        hurst_values = []
        indices = []
        
        for start in range(0, N - self.window_size + 1, self.step):
            end = start + self.window_size
            segment = signal[start:end]
            
            _, _, h = self.dfa.compute(segment)
            hurst_values.append(h)
            indices.append(start + self.window_size // 2)
        
        return pd.Series(hurst_values, index=indices)


class CUSUMDetector:
    """
    CUSUM (Cumulative Sum) detector for changes in H(t).
    """
    
    def __init__(self, threshold=5, drift=0.5):
        self.threshold = threshold
        self.drift = drift
    
    def detect(self, signal):
        """
        Apply CUSUM to detect changes.
        
        Returns:
        --------
        alarms : np.ndarray
            Binary alarm series
        """
        signal = np.asarray(signal, dtype=float)
        mean_val = np.mean(signal)
        std_val = np.std(signal)
        
        # Normalized signal
        z = (signal - mean_val) / (std_val + 1e-10)
        
        # CUSUM statistics
        s_pos = np.zeros(len(signal))
        s_neg = np.zeros(len(signal))
        
        for i in range(1, len(signal)):
            s_pos[i] = max(0, s_pos[i-1] + z[i] - self.drift)
            s_neg[i] = max(0, s_neg[i-1] - z[i] - self.drift)
        
        # Alarms
        alarms = ((s_pos > self.threshold) | (s_neg > self.threshold)).astype(int)
        return alarms


class DoubleControlFractal:
    """
    Main class implementing the three-level double control method
    with fractal correction.
    
    Levels:
    -------
    Level 0 (Pre-alarm): ΔH(t) + CUSUM on H(t)
    Level 1 (Local): Fractal threshold T(t,n) = μ_t ± k·σ_0·n^(H(t)-0.5)
    Level 2 (Fluctuation): F(n) deviation from n^H
    
    Final decision: Majority voting or AND-logic
    """
    
    def __init__(self, 
                 window_size=200,
                 hurst_step=50,
                 k=3.0,
                 cusum_threshold=5,
                 cusum_drift=0.5,
                 n_min=10,
                 n_max=100,
                 voting_mode='majority'):
        """
        Parameters:
        -----------
        window_size : int
            Window size for Hurst exponent computation
        hurst_step : int
            Step size for sliding window
        k : float
            Threshold multiplier for fractal threshold
        cusum_threshold : float
            CUSUM detection threshold
        cusum_drift : float
            CUSUM drift parameter
        n_min, n_max : int
            Range of aggregation scales
        voting_mode : str
            'majority' or 'and' - how to combine levels
        """
        self.window_size = window_size
        self.hurst_step = hurst_step
        self.k = k
        self.n_min = n_min
        self.n_max = n_max
        self.voting_mode = voting_mode
        
        # Initialize components
        self.hurst_estimator = SlidingWindowHurst(
            window_size=window_size,
            step=hurst_step
        )
        self.cusum = CUSUMDetector(threshold=cusum_threshold, drift=cusum_drift)
        self.dfa = DetrendedFluctuationAnalysis()
        
        # Base statistics (computed on normal segment)
        self.base_mu = None
        self.base_sigma = None
        
        # Internal state
        self.hurst_series = None
        self.level0_alarms = None
        self.level1_alarms = None
        self.level2_alarms = None
        self.final_alarms = None
    
    def fit_normal(self, normal_signal):
        """
        Fit base statistics on normal signal segment.
        
        Parameters:
        -----------
        normal_signal : np.ndarray
            Normal (non-anomalous) signal for computing baseline statistics
        """
        normal_signal = np.asarray(normal_signal, dtype=float)
        self.base_mu = np.mean(normal_signal)
        self.base_sigma = np.std(normal_signal)
        print(f"Base statistics: μ={self.base_mu:.4f}, σ={self.base_sigma:.4f}")
    
    def compute_fractal_threshold(self, hurst_val, n_scales=None):
        """
        Compute fractal-based adaptive threshold.
        
        T(t,n) = μ_t ± k · σ_0 · n^(H(t) - 0.5)
        
        Parameters:
        -----------
        hurst_val : float
            Current Hurst exponent estimate
        n_scales : np.ndarray
            Scales to compute threshold for
        
        Returns:
        --------
        upper, lower : float
            Adaptive thresholds
        """
        if self.base_sigma is None:
            raise ValueError("Must call fit_normal() first")
        
        if n_scales is None:
            n_scales = np.arange(self.n_min, self.n_max + 1)
        
        # Fractal scaling
        scaling = n_scales ** (hurst_val - 0.5)
        thresholds = self.k * self.base_sigma * scaling
        
        upper = self.base_mu + np.max(thresholds)
        lower = self.base_mu - np.max(thresholds)
        
        return upper, lower
    
    def level0_prealarm(self, signal):
        """
        Level 0: Pre-alarm detection using ΔH(t) and CUSUM on H(t).
        
        Detects early warning signs before full anomaly manifestation.
        """
        signal = np.asarray(signal, dtype=float)
        
        # Compute H(t)
        self.hurst_series = self.hurst_estimator.compute(signal)
        
        # Compute ΔH(t) - rate of change
        delta_h = self.hurst_series.diff().abs()
        
        # CUSUM on H(t)
        h_values = self.hurst_series.values
        cusum_alarms = self.cusum.detect(h_values)
        
        # Combine: alarm if either ΔH is large OR CUSUM triggers
        delta_h_threshold = delta_h.quantile(0.95) * 1.5
        delta_alarms = (delta_h > delta_h_threshold).astype(int).values

        # Level 0 alarm (OR logic for sensitivity)
        level0 = np.zeros(len(signal), dtype=int)
        cusum_full = np.zeros(len(signal), dtype=int)

        # Map CUSUM alarms to full signal length
        for i, idx in enumerate(self.hurst_series.index):
            if idx < len(signal):
                cusum_full[idx] = int(cusum_alarms[i])

        # Pad delta_alarms if needed
        if len(delta_alarms) < len(signal):
            delta_padded = np.pad(delta_alarms, (0, len(signal) - len(delta_alarms)), 'edge')
        else:
            delta_padded = delta_alarms[:len(signal)]

        level0 = ((delta_padded.astype(int) | cusum_full)).astype(int)
        
        self.level0_alarms = level0
        return level0
    
    def level1_local(self, signal):
        """
        Level 1: Local threshold exceedance with fractal correction.
        
        Uses adaptive threshold T(t,n) that depends on H(t).
        """
        signal = np.asarray(signal, dtype=float)
        
        if self.base_sigma is None:
            raise ValueError("Must call fit_normal() first")
        
        level1 = np.zeros(len(signal))
        
        # Use sliding windows
        for start in range(0, len(signal) - self.window_size + 1, self.hurst_step):
            end = start + self.window_size
            segment = signal[start:end]
            
            # Compute local Hurst
            _, _, h_local = self.dfa.compute(segment)
            
            # Compute fractal threshold
            upper, lower = self.compute_fractal_threshold(h_local)
            
            # Check exceedance
            segment_exceeds = ((segment > upper) | (segment < lower)).astype(int)
            
            level1[start:end] = np.maximum(level1[start:end], segment_exceeds)
        
        self.level1_alarms = level1
        return level1
    
    def level2_fluctuation(self, signal):
        """
        Level 2: Fluctuation analysis - detect deviation of F(n) from n^H.
        
        Monitors whether the fluctuation function follows expected scaling.
        """
        signal = np.asarray(signal, dtype=float)
        level2 = np.zeros(len(signal))
        
        # Use sliding windows
        for start in range(0, len(signal) - self.window_size + 1, self.hurst_step):
            end = start + self.window_size
            segment = signal[start:end]
            
            # Compute DFA
            scales, fluc, h_est = self.dfa.compute(segment)
            
            # Expected fluctuation: F(n) ~ n^H
            valid = ~np.isnan(fluc) & (fluc > 0)
            if np.sum(valid) < 2:
                continue
            
            scales_valid = scales[valid]
            fluc_valid = fluc[valid]
            
            # Expected values based on H
            log_expected = h_est * np.log(scales_valid) + np.mean(np.log(fluc_valid) - h_est * np.log(scales_valid))
            expected = np.exp(log_expected)
            
            # Deviation
            deviation = np.abs(fluc_valid - expected) / (expected + 1e-10)
            
            # If average deviation > 20%, flag as anomalous
            if np.mean(deviation) > 0.2:
                level2[start:end] = 1
        
        self.level2_alarms = level2
        return level2
    
    def combine_levels(self, mode=None):
        """
        Combine detection levels using voting logic.
        
        Parameters:
        -----------
        mode : str
            'majority' - at least 2 out of 3 levels must alarm
            'and' - all 3 levels must alarm
            'or' - any level alarms (most sensitive)
        
        Returns:
        --------
        final_alarms : np.ndarray
            Combined alarm series
        """
        if mode is None:
            mode = self.voting_mode
        
        if self.level0_alarms is None or self.level1_alarms is None or self.level2_alarms is None:
            raise ValueError("Must run all levels before combining")
        
        # Ensure same length
        min_len = min(len(self.level0_alarms), len(self.level1_alarms), len(self.level2_alarms))
        l0 = self.level0_alarms[:min_len]
        l1 = self.level1_alarms[:min_len]
        l2 = self.level2_alarms[:min_len]
        
        alarm_sum = l0 + l1 + l2
        
        if mode == 'majority':
            # At least 2 out of 3
            final = (alarm_sum >= 2).astype(int)
        elif mode == 'and':
            # All 3 must agree
            final = (alarm_sum == 3).astype(int)
        elif mode == 'or':
            # Any alarm
            final = (alarm_sum >= 1).astype(int)
        else:
            raise ValueError(f"Unknown voting mode: {mode}")
        
        self.final_alarms = final
        return final
    
    def detect(self, signal, normal_segment=None, return_details=False):
        """
        Full detection pipeline.
        
        Parameters:
        -----------
        signal : np.ndarray
            Input signal to analyze
        normal_segment : np.ndarray
            Normal signal segment for baseline statistics (optional)
        return_details : bool
            Whether to return detailed results
        
        Returns:
        --------
        alarms : np.ndarray
            Binary alarm series
        details : dict (if return_details=True)
            Detailed detection results
        """
        signal = np.asarray(signal, dtype=float)
        
        # Fit normal statistics if provided
        if normal_segment is not None:
            self.fit_normal(normal_segment)
        elif self.base_sigma is None:
            # Use first 20% of signal as normal baseline
            normal_len = len(signal) // 5
            print(f"Using first {normal_len} points as normal baseline")
            self.fit_normal(signal[:normal_len])
        
        # Run all levels
        print("Running Level 0 (Pre-alarm)...")
        self.level0_prealarm(signal)
        
        print("Running Level 1 (Local threshold)...")
        self.level1_local(signal)
        
        print("Running Level 2 (Fluctuation analysis)...")
        self.level2_fluctuation(signal)
        
        # Combine
        print("Combining detection levels...")
        alarms = self.combine_levels()
        
        if return_details:
            details = {
                'level0': self.level0_alarms.copy(),
                'level1': self.level1_alarms.copy(),
                'level2': self.level2_alarms.copy(),
                'final': self.final_alarms.copy(),
                'hurst_series': self.hurst_series
            }
            return alarms.copy(), details

        return alarms.copy()
    
    def get_lead_time(self, true_attack_start, tolerance=100):
        """
        Compute lead time: how early Pre-alarm detects before true attack.
        
        Parameters:
        -----------
        true_attack_start : int
            Index where attack actually starts
        tolerance : int
            Tolerance window for matching alarms
        
        Returns:
        --------
        lead_time : int
            Positive = early detection, Negative = late detection
        """
        if self.level0_alarms is None:
            raise ValueError("Must run detection first")
        
        # Find first Level 0 alarm near attack
        search_start = max(0, true_attack_start - tolerance)
        search_end = min(len(self.level0_alarms), true_attack_start + tolerance)
        
        alarms_in_window = self.level0_alarms[search_start:search_end]
        alarm_indices = np.where(alarms_in_window == 1)[0]
        
        if len(alarm_indices) == 0:
            return None  # No detection
        
        # First alarm relative to attack start
        first_alarm_idx = alarm_indices[0] + search_start
        lead_time = first_alarm_idx - true_attack_start
        
        return lead_time


class MetricsCalculator:
    """
    Calculate detection metrics: Precision, Recall, F1, Lead-time.
    """
    
    @staticmethod
    def point_metrics(predicted, actual, tolerance=0):
        """
        Calculate point-wise precision, recall, F1.
        
        Parameters:
        -----------
        predicted : np.ndarray
            Predicted alarms (binary)
        actual : np.ndarray
            True labels (binary)
        tolerance : int
            Tolerance window for matching
        
        Returns:
        --------
        precision, recall, f1 : float
        """
        predicted = np.asarray(predicted, dtype=int)
        actual = np.asarray(actual, dtype=int)
        
        # Ensure same length
        min_len = min(len(predicted), len(actual))
        predicted = predicted[:min_len]
        actual = actual[:min_len]
        
        if tolerance > 0:
            # Expand actual anomalies with tolerance
            actual_expanded = np.zeros_like(actual)
            anomaly_indices = np.where(actual == 1)[0]
            
            for idx in anomaly_indices:
                start = max(0, idx - tolerance)
                end = min(len(actual_expanded), idx + tolerance + 1)
                actual_expanded[start:end] = 1
            
            actual = actual_expanded
        
        tp = np.sum((predicted == 1) & (actual == 1))
        fp = np.sum((predicted == 1) & (actual == 0))
        fn = np.sum((predicted == 0) & (actual == 1))
        
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
        
        return precision, recall, f1
    
    @staticmethod
    def event_based_metrics(predicted, actual, tolerance=100):
        """
        Calculate event-based metrics (detect anomaly events, not points).
        
        Parameters:
        -----------
        predicted : np.ndarray
            Predicted alarms (binary)
        actual : np.ndarray
            True labels (binary)
        tolerance : int
            Tolerance window for matching
        
        Returns:
        --------
        precision, recall, f1 : float
        """
        # Find anomaly events in actual
        actual_events = MetricsCalculator._find_events(actual)
        predicted_events = MetricsCalculator._find_events(predicted)
        
        true_positives = 0
        for pred_event in predicted_events:
            for actual_event in actual_events:
                # Check if prediction is within tolerance of actual
                if abs(pred_event['center'] - actual_event['center']) < tolerance:
                    true_positives += 1
                    break
        
        precision = true_positives / len(predicted_events) if len(predicted_events) > 0 else 0
        recall = true_positives / len(actual_events) if len(actual_events) > 0 else 0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
        
        return precision, recall, f1
    
    @staticmethod
    def _find_events(binary_series, min_gap=50):
        """
        Find contiguous anomaly events in binary series.
        """
        events = []
        in_event = False
        event_start = 0
        
        for i in range(len(binary_series)):
            if binary_series[i] == 1 and not in_event:
                in_event = True
                event_start = i
            elif binary_series[i] == 0 and in_event:
                in_event = False
                event_end = i - 1
                events.append({
                    'start': event_start,
                    'end': event_end,
                    'center': (event_start + event_end) // 2,
                    'duration': event_end - event_start + 1
                })
        
        # Close final event
        if in_event:
            event_end = len(binary_series) - 1
            events.append({
                'start': event_start,
                'end': event_end,
                'center': (event_start + event_end) // 2,
                'duration': event_end - event_start + 1
            })
        
        return events


if __name__ == "__main__":
    print("Testing Double Control Fractal Method...")
    
    # Generate test signal with known anomaly
    np.random.seed(42)
    N = 2000
    
    # Normal signal (fractional noise with H ≈ 0.6)
    normal = np.random.randn(N // 2) * 0.5
    
    # Anomalous signal (gradual drift + increased variance)
    anomaly_len = N // 2
    t = np.linspace(0, 1, anomaly_len)
    drift = 2 * t**2  # Quadratic drift
    anomaly = np.random.randn(anomaly_len) * 1.5 + drift + 3
    
    # Combine
    signal = np.concatenate([normal, anomaly])
    actual_labels = np.concatenate([np.zeros(N // 2), np.ones(anomaly_len)])
    
    print(f"\nSignal length: {len(signal)}")
    print(f"Anomaly starts at index: {N // 2}")
    
    # Run detection
    detector = DoubleControlFractal(
        window_size=150,
        hurst_step=30,
        k=3.0,
        voting_mode='majority'
    )
    
    # Use first portion as normal baseline
    normal_segment = signal[:N // 4]
    
    alarms, details = detector.detect(signal, normal_segment=normal_segment, return_details=True)
    
    # Calculate metrics
    calc = MetricsCalculator()
    prec, rec, f1 = calc.point_metrics(alarms, actual_labels, tolerance=50)
    
    print(f"\n{'='*60}")
    print(f"DETECTION RESULTS")
    print(f"{'='*60}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall:    {rec:.4f}")
    print(f"F1-Score:  {f1:.4f}")
    
    # Lead time
    lead = detector.get_lead_time(N // 2, tolerance=200)
    if lead is not None:
        print(f"\nLead time: {lead} points ({'early' if lead < 0 else 'late'})")
    else:
        print("\nLead time: Not detected")
    
    # Level breakdown
    print(f"\nAlarm rates by level:")
    print(f"  Level 0 (Pre-alarm):    {np.mean(details['level0']):.4f}")
    print(f"  Level 1 (Local):        {np.mean(details['level1']):.4f}")
    print(f"  Level 2 (Fluctuation):  {np.mean(details['level2']):.4f}")
    print(f"  Final (Majority):       {np.mean(alarms):.4f}")
    
    print("\nDouble Control Fractal method loaded successfully!")
