import unittest
import numpy as np
from real_anomaly_plot import dfa_hurst_full, compute_metrics  # Імпорт функцій з основного файлу

class TestRealAnomalyPlot(unittest.TestCase):
    """
    Клас для модульних тестів функцій з real_anomaly_plot.py.
    """

    def setUp(self):
        """
        Підготовка тестових даних перед кожним тестом.
        """
        # Синтетичний ряд для тестування DFA (відомий показник Херста ~0.5 для випадкового шуму)
        np.random.seed(42)  # Для відтворюваності
        self.test_series = np.random.normal(0, 1, 500)  # 500 точок випадкового шуму
        self.window = 100
        self.step = 5

    def test_dfa_hurst_full_basic(self):
        """
        Тест базової функціональності dfa_hurst_full: перевіряє розмірність та діапазон H.
        """
        H = dfa_hurst_full(self.test_series, window=self.window, step=self.step)
        
        # Перевірка розмірності: H має бути масивом довжиною len(series)
        self.assertEqual(len(H), len(self.test_series))
        
        # Перевірка діапазону: H має бути в межах [0.1, 0.9] (як у функції)
        self.assertTrue(np.all(H >= 0.1))
        self.assertTrue(np.all(H <= 0.9))
        
        # Перевірка типу: має бути numpy array з float64
        self.assertIsInstance(H, np.ndarray)
        self.assertEqual(H.dtype, np.float64)

    def test_dfa_hurst_full_known_series(self):
        """
        Тест з відомим рядом: для випадкового шуму H має бути близько 0.5.
        """
        H = dfa_hurst_full(self.test_series, window=self.window, step=self.step)
        
        # Середнє H має бути близько 0.5 для випадкового процесу
        mean_H = np.mean(H[self.window:])  # Ігноруємо перші window точок
        self.assertAlmostEqual(mean_H, 0.5, delta=0.2)  # Допуск ±0.2 для варіації

    def test_dfa_hurst_full_edge_cases(self):
        """
        Тест крайніх випадків: короткий ряд, постійний ряд.
        """
        # Короткий ряд (менше window)
        short_series = np.array([1, 2, 3, 4, 5])
        H_short = dfa_hurst_full(short_series, window=3, step=1)
        self.assertEqual(len(H_short), len(short_series))
        
        # Постійний ряд (H має бути близько 0.5 або нижче)
        constant_series = np.full(200, 5.0)
        H_const = dfa_hurst_full(constant_series, window=self.window, step=self.step)
        self.assertTrue(np.all(H_const >= 0.1) and np.all(H_const <= 0.9))

    def test_compute_metrics_basic(self):
        """
        Тест базової функціональності compute_metrics: правильність TP, FP, FN.
        """
        detected = np.array([10, 20, 30])
        gt = np.array([15, 25, 35])
        tol = 5
        total = 100
        
        metrics = compute_metrics(detected, gt, tol, total)
        
        # Очікувані: TP=3 (всі detected в межах tol від gt), FP=0, FN=0
        self.assertEqual(metrics["TP"], 3)
        self.assertEqual(metrics["FP"], 0)
        self.assertEqual(metrics["FN"], 0)
        self.assertAlmostEqual(metrics["Precision"], 1.0)
        self.assertAlmostEqual(metrics["Recall"], 1.0)
        self.assertAlmostEqual(metrics["F1"], 1.0)

    def test_compute_metrics_no_matches(self):
        """
        Тест compute_metrics без збігів: FP і FN.
        """
        detected = np.array([100, 200])
        gt = np.array([10, 20])
        tol = 5
        total = 100
        
        metrics = compute_metrics(detected, gt, tol, total)
        
        # Очікувані: TP=0, FP=2, FN=2
        self.assertEqual(metrics["TP"], 0)
        self.assertEqual(metrics["FP"], 2)
        self.assertEqual(metrics["FN"], 2)
        self.assertAlmostEqual(metrics["Precision"], 0.0)
        self.assertAlmostEqual(metrics["Recall"], 0.0)
        self.assertAlmostEqual(metrics["F1"], 0.0)

if __name__ == '__main__':
    unittest.main()