"""Bayesian Optimization real -- EXP-003 (spec secao 20 e 12).

Gaussian Process (scikit-learn `GaussianProcessRegressor`, kernel Matern)
+ Expected Improvement (EI) como acquisition function. Nao e um stub: o GP
e treinado de verdade a cada iteracao sobre os pontos observados, e o
proximo ponto e escolhido maximizando EI sobre uma grade densa de candidatos.

Fluxo (spec secao 12):
1. `n_initial` pontos aleatorios (seed fixa) para "aquecer" o GP;
2. a cada iteracao restante do orcamento: fit do GP, calculo de EI numa
   grade densa, escolha do x com maior EI, medicao real no simulador,
   atualizacao do dataset.
"""

from __future__ import annotations

import time

import numpy as np
from scipy.stats import norm
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern

from src.beamline.simulator.peak_simulator import PeakSimulator
from src.decision.strategy_result import StrategyResult


def _expected_improvement(
    candidates: np.ndarray,
    gp: GaussianProcessRegressor,
    y_best: float,
    xi: float = 0.01,
) -> np.ndarray:
    """EI(x) para maximizacao: E[max(f(x) - y_best - xi, 0)]."""
    mu, sigma = gp.predict(candidates.reshape(-1, 1), return_std=True)
    sigma = np.maximum(sigma, 1e-9)
    improvement = mu - y_best - xi
    z = improvement / sigma
    ei = improvement * norm.cdf(z) + sigma * norm.pdf(z)
    ei[sigma < 1e-9] = 0.0
    return ei


def run_bayesian_optimization(
    simulator: PeakSimulator,
    budget: int,
    x_min: float = 0.0,
    x_max: float = 100.0,
    seed: int = 0,
    n_initial: int = 5,
    n_candidates: int = 2000,
) -> StrategyResult:
    """Executa Bayesian Optimization real (GP + EI) com orcamento `budget`."""
    if n_initial > budget:
        n_initial = budget

    result = StrategyResult(strategy_name="bayesian_optimization")
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)

    kernel = ConstantKernel(1.0, (1e-3, 1e3)) * Matern(
        length_scale=5.0, length_scale_bounds=(1e-1, 50.0), nu=2.5
    )
    gp = GaussianProcessRegressor(
        kernel=kernel,
        alpha=1e-4,
        normalize_y=True,
        n_restarts_optimizer=3,
        random_state=seed,
    )

    # Fase inicial: pontos aleatorios para aquecer o GP.
    initial_positions = rng.uniform(x_min, x_max, size=n_initial)
    for x in initial_positions:
        y = simulator.measure(float(x))
        result.record(float(x), y)

    candidates = np.linspace(x_min, x_max, n_candidates)

    # Fase sequencial: EI guia a proxima medicao.
    while result.number_of_measurements < budget:
        X = np.array(result.measurements_x).reshape(-1, 1)
        y = np.array(result.measurements_y)
        gp.fit(X, y)

        ei = _expected_improvement(candidates, gp, y_best=y.max())
        next_x = float(candidates[int(np.argmax(ei))])

        value = simulator.measure(next_x)
        result.record(next_x, value)

    result.convergence_time_seconds = time.perf_counter() - t0
    return result
