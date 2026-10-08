"""Grid Scan determinístico -- EXP-001 (spec secao 20).

Estrategia de referencia tradicional: varre `budget` pontos igualmente
espacados em [x_min, x_max] e mede todos, sem nenhuma adaptacao ao sinal
observado. Serve de baseline "metodo tradicional" (spec secao 3).
"""

from __future__ import annotations

import time

import numpy as np

from src.beamline.simulator.peak_simulator import PeakSimulator
from src.decision.strategy_result import StrategyResult


def run_grid_scan(
    simulator: PeakSimulator,
    budget: int,
    x_min: float = 0.0,
    x_max: float = 100.0,
) -> StrategyResult:
    """Executa um grid scan de `budget` pontos igualmente espacados."""
    result = StrategyResult(strategy_name="grid")
    t0 = time.perf_counter()
    positions = np.linspace(x_min, x_max, budget)
    for x in positions:
        y = simulator.measure(float(x))
        result.record(float(x), y)
    result.convergence_time_seconds = time.perf_counter() - t0
    return result
