"""Random Search com seed fixa -- EXP-002 (spec secao 20).

Estrategia baseline: sorteia `budget` pontos uniformemente em [x_min, x_max]
usando um RNG com seed fixa (reprodutibilidade/determinismo exigidos pelos
testes). Nao usa nenhuma informacao dos pontos ja medidos.
"""

from __future__ import annotations

import time

import numpy as np

from src.beamline.simulator.peak_simulator import PeakSimulator
from src.decision.strategy_result import StrategyResult


def run_random_search(
    simulator: PeakSimulator,
    budget: int,
    x_min: float = 0.0,
    x_max: float = 100.0,
    seed: int = 0,
) -> StrategyResult:
    """Executa uma busca aleatoria de `budget` pontos com seed fixa."""
    result = StrategyResult(strategy_name="random_search")
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    positions = rng.uniform(x_min, x_max, size=budget)
    for x in positions:
        y = simulator.measure(float(x))
        result.record(float(x), y)
    result.convergence_time_seconds = time.perf_counter() - t0
    return result
