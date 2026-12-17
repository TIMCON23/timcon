from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

try:
    from benchmark_experiments.double_control_fractal import (
        DoubleControlFractal,
        MetricsCalculator,
    )
except ImportError:  # pragma: no cover
    DoubleControlFractal = None  # type: ignore[assignment]
    MetricsCalculator = None  # type: ignore[assignment]


@dataclass(frozen=True)
class AblationConfig:
    """Конфігурація абляції для контрольного бенчмарку DEC проти Random Walk / LRD."""

    name: str
    window_size: int = 200
    hurst_step: int = 50
    k: float = 3.0
    cusum_threshold: float = 5.0
    cusum_drift: float = 0.5
    voting_mode: str = "majority"
    causal: bool = True
    freeze_on_step: bool = True


DEFAULT_SCENARIOS: tuple[str, ...] = (
    "RW-0",
    "LRD-H",
    "DRIFT-L",
    "STEP-SHIFT",
    "SPIKE-MIX",
)


def build_ablation_configs() -> list[dict[str, Any]]:
    """Повертає стандартний набір конфігурацій абляції DEC (у форматі словників)."""
    configs = [
        AblationConfig(
            name="dec_causal_frozen",
            window_size=200,
            hurst_step=50,
            k=3.0,
            cusum_threshold=5.0,
            cusum_drift=0.5,
            voting_mode="majority",
            causal=True,
            freeze_on_step=True,
        ),
        AblationConfig(
            name="dec_causal_unfrozen",
            window_size=200,
            hurst_step=50,
            k=3.0,
            cusum_threshold=5.0,
            cusum_drift=0.5,
            voting_mode="majority",
            causal=True,
            freeze_on_step=False,
        ),
        AblationConfig(
            name="dec_strict_and",
            window_size=200,
            hurst_step=50,
            k=3.5,
            cusum_threshold=6.0,
            cusum_drift=0.5,
            voting_mode="and",
            causal=True,
            freeze_on_step=True,
        ),
        AblationConfig(
            name="dec_noncausal_baseline",
            window_size=200,
            hurst_step=50,
            k=3.0,
            cusum_threshold=5.0,
            cusum_drift=0.5,
            voting_mode="majority",
            causal=False,
            freeze_on_step=False,
        ),
    ]
    return [asdict(cfg) for cfg in configs]


def _generate_scenario(
    scenario: str,
    n: int,
    hurst: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Генерує синтетичний сигнал і бінарні мітки для контрольного сценарію."""
    t = np.arange(n, dtype=float)
    labels = np.zeros(n, dtype=int)

    if scenario == "RW-0":
        # Чистий Random Walk (пастка одиничного кореня без аномалій).
        signal = np.cumsum(rng.normal(0.0, 0.5, size=n))
        return signal - signal[0], labels

    # Базовий квазіперіодичний сигнал + автокорегований шум.
    base = 5.0 * np.sin(2.0 * np.pi * t / 400.0)
    alpha = float(np.clip(2.0 * hurst - 1.0, 0.0, 0.92))
    noise = np.zeros(n, dtype=float)
    eps = rng.normal(0.0, 0.6, size=n)
    for i in range(1, n):
        noise[i] = alpha * noise[i - 1] + eps[i]
    signal = base + noise

    start = int(n * 0.65)
    if scenario == "LRD-H":
        # Зміна режиму корельованості без різкого зсуву.
        regime = np.zeros(n, dtype=float)
        regime[start:] = np.cumsum(rng.normal(0.015, 0.25, size=n - start))
        signal = signal + regime
        labels[start:] = 1
    elif scenario == "DRIFT-L":
        span = max(1, n - start)
        ramp = np.linspace(0.0, 1.0, span)
        signal[start:] += 8.0 * (ramp ** 2)
        labels[start:] = 1
    elif scenario == "STEP-SHIFT":
        signal[start:] += 12.0
        labels[start:] = 1
    elif scenario == "SPIKE-MIX":
        spike_idx = rng.choice(np.arange(start, n), size=max(3, (n - start) // 40), replace=False)
        signal[spike_idx] += rng.choice([-18.0, 18.0], size=len(spike_idx))
        labels[spike_idx] = 1
    else:
        raise ValueError(f"Unsupported control scenario: {scenario}")

    return signal, labels


def _point_metrics(pred: np.ndarray, actual: np.ndarray) -> tuple[float, float, float]:
    if MetricsCalculator is not None:
        return MetricsCalculator.point_metrics(pred, actual, tolerance=0)
    tp = int(np.sum((pred == 1) & (actual == 1)))
    fp = int(np.sum((pred == 1) & (actual == 0)))
    fn = int(np.sum((pred == 0) & (actual == 1)))
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return precision, recall, f1


def evaluate_configs(
    configs: list[dict[str, Any]],
    scenarios: list[str] | tuple[str, ...] = DEFAULT_SCENARIOS,
    n_runs: int = 12,
    n: int = 1200,
    hurst: float = 0.8,
    base_seed: int = 2026,
) -> pd.DataFrame:
    """Оцінює конфігурації DEC на контрольних сценаріях і повертає агрегований DataFrame."""
    rows: list[dict[str, Any]] = []
    normal_end = max(50, n // 5)

    for cfg_idx, cfg in enumerate(configs):
        cfg_name = str(cfg.get("name", f"config_{cfg_idx}"))
        for sc_idx, scenario in enumerate(scenarios):
            precisions: list[float] = []
            recalls: list[float] = []
            f1s: list[float] = []
            alarm_rates: list[float] = []

            for run_idx in range(int(n_runs)):
                seed = int(base_seed) + cfg_idx * 10_000 + sc_idx * 1_000 + run_idx
                rng = np.random.default_rng(seed)
                signal, y_true = _generate_scenario(scenario, n=int(n), hurst=float(hurst), rng=rng)

                if DoubleControlFractal is not None:
                    detector = DoubleControlFractal(
                        window_size=int(cfg.get("window_size", 200)),
                        hurst_step=int(cfg.get("hurst_step", 50)),
                        k=float(cfg.get("k", 3.0)),
                        cusum_threshold=float(cfg.get("cusum_threshold", 5.0)),
                        cusum_drift=float(cfg.get("cusum_drift", 0.5)),
                        voting_mode=str(cfg.get("voting_mode", "majority")),
                        causal=bool(cfg.get("causal", True)),
                        freeze_on_step=bool(cfg.get("freeze_on_step", True)),
                    )
                    preds = detector.detect(signal, normal_segment=signal[:normal_end], return_details=False)
                else:
                    # Резервний простий 3-sigma детектор на випадок відсутності double_control_fractal.
                    mu = float(np.mean(signal[:normal_end]))
                    sigma = float(np.std(signal[:normal_end])) or 1.0
                    preds = (np.abs(signal - mu) > float(cfg.get("k", 3.0)) * sigma).astype(int)

                prec, rec, f1 = _point_metrics(np.asarray(preds, dtype=int), y_true)
                precisions.append(prec)
                recalls.append(rec)
                f1s.append(f1)
                alarm_rates.append(float(np.mean(preds)))

            rows.append(
                {
                    "config": cfg_name,
                    "scenario": scenario,
                    "n_runs": int(n_runs),
                    "n": int(n),
                    "hurst": float(hurst),
                    "causal": bool(cfg.get("causal", True)),
                    "freeze_on_step": bool(cfg.get("freeze_on_step", True)),
                    "voting_mode": str(cfg.get("voting_mode", "majority")),
                    "precision_mean": float(np.mean(precisions)),
                    "recall_mean": float(np.mean(recalls)),
                    "f1_mean": float(np.mean(f1s)),
                    "f1_std": float(np.std(f1s)),
                    "alarm_rate_mean": float(np.mean(alarm_rates)),
                }
            )

    return pd.DataFrame(rows)


def export_benchmark_results(
    metrics: pd.DataFrame,
    out_dir: Path | str,
    seed: int = 2026,
) -> dict[str, str]:
    """Зберігає результати контрольного бенчмарку у CSV та JSON."""
    target_dir = Path(out_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    csv_path = target_dir / "dec_rw_metrics.csv"
    summary_path = target_dir / "dec_rw_summary.json"

    metrics.to_csv(csv_path, index=False)

    by_config: dict[str, Any] = {}
    if not metrics.empty and "config" in metrics.columns:
        for cfg_name, group in metrics.groupby("config", sort=False):
            by_config[str(cfg_name)] = {
                "f1_mean": float(group["f1_mean"].mean()),
                "precision_mean": float(group["precision_mean"].mean()),
                "recall_mean": float(group["recall_mean"].mean()),
                "rw0_alarm_rate_mean": float(
                    group.loc[group["scenario"] == "RW-0", "alarm_rate_mean"].mean()
                )
                if "RW-0" in set(group["scenario"])
                else None,
            }

    payload = {
        "seed": int(seed),
        "rows": int(len(metrics)),
        "by_config": by_config,
        "artifacts": {
            "csv": str(csv_path),
            "summary_json": str(summary_path),
        },
    }
    summary_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    return {
        "csv": str(csv_path),
        "summary_json": str(summary_path),
    }