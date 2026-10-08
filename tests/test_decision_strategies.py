"""Testes reais das 3 estrategias de decisao (grid/random/BO), com seed fixa
e resultados deterministicos/reprodutiveis -- sem mock da logica central."""

from __future__ import annotations

from src.beamline.simulator.peak_simulator import PeakSimulator, PeakSimulatorConfig
from src.decision.bayesian_optimization import run_bayesian_optimization
from src.decision.grid import run_grid_scan
from src.decision.random_search import run_random_search

CONFIG = PeakSimulatorConfig(peak_position=68.0, peak_amplitude=0.82, peak_width=6.0, noise_std=0.01)


def test_grid_scan_uses_exact_budget_and_is_deterministic():
    sim_a = PeakSimulator(config=CONFIG, seed=0)
    sim_b = PeakSimulator(config=CONFIG, seed=0)

    result_a = run_grid_scan(sim_a, budget=25, x_min=CONFIG.x_min, x_max=CONFIG.x_max)
    result_b = run_grid_scan(sim_b, budget=25, x_min=CONFIG.x_min, x_max=CONFIG.x_max)

    assert result_a.number_of_measurements == 25
    assert result_a.measurements_x == result_b.measurements_x
    assert result_a.measurements_y == result_b.measurements_y
    assert result_a.best_x == result_b.best_x


def test_grid_scan_finds_region_near_peak():
    sim = PeakSimulator(config=CONFIG, seed=0)
    result = run_grid_scan(sim, budget=50, x_min=CONFIG.x_min, x_max=CONFIG.x_max)
    assert abs(result.best_x - CONFIG.peak_position) < 3.0


def test_random_search_is_reproducible_with_fixed_seed():
    sim_a = PeakSimulator(config=CONFIG, seed=0)
    sim_b = PeakSimulator(config=CONFIG, seed=0)

    result_a = run_random_search(sim_a, budget=25, x_min=CONFIG.x_min, x_max=CONFIG.x_max, seed=7)
    result_b = run_random_search(sim_b, budget=25, x_min=CONFIG.x_min, x_max=CONFIG.x_max, seed=7)

    assert result_a.measurements_x == result_b.measurements_x
    assert result_a.best_x == result_b.best_x


def test_random_search_different_seeds_differ():
    sim_a = PeakSimulator(config=CONFIG, seed=0)
    sim_b = PeakSimulator(config=CONFIG, seed=0)

    result_a = run_random_search(sim_a, budget=25, x_min=CONFIG.x_min, x_max=CONFIG.x_max, seed=1)
    result_b = run_random_search(sim_b, budget=25, x_min=CONFIG.x_min, x_max=CONFIG.x_max, seed=2)

    assert result_a.measurements_x != result_b.measurements_x


def test_bayesian_optimization_is_reproducible_with_fixed_seed():
    sim_a = PeakSimulator(config=CONFIG, seed=0)
    sim_b = PeakSimulator(config=CONFIG, seed=0)

    result_a = run_bayesian_optimization(
        sim_a, budget=20, x_min=CONFIG.x_min, x_max=CONFIG.x_max, seed=3, n_initial=5
    )
    result_b = run_bayesian_optimization(
        sim_b, budget=20, x_min=CONFIG.x_min, x_max=CONFIG.x_max, seed=3, n_initial=5
    )

    assert result_a.measurements_x == result_b.measurements_x
    assert result_a.best_x == result_b.best_x
    assert result_a.number_of_measurements == 20


def test_bayesian_optimization_converges_near_peak():
    sim = PeakSimulator(config=CONFIG, seed=0)
    result = run_bayesian_optimization(
        sim, budget=25, x_min=CONFIG.x_min, x_max=CONFIG.x_max, seed=3, n_initial=5
    )
    assert abs(result.best_x - CONFIG.peak_position) < 3.0


def test_bayesian_optimization_is_at_least_as_sample_efficient_as_random_on_average():
    """BO deve, em media sobre varias seeds, chegar mais perto do pico que
    random search com o mesmo orcamento -- comparacao real, sem numeros fixos."""
    budget = 15
    errors_bo = []
    errors_random = []

    for seed in range(5):
        sim_bo = PeakSimulator(config=CONFIG, seed=100 + seed)
        sim_random = PeakSimulator(config=CONFIG, seed=100 + seed)

        result_bo = run_bayesian_optimization(
            sim_bo, budget=budget, x_min=CONFIG.x_min, x_max=CONFIG.x_max, seed=seed, n_initial=5
        )
        result_random = run_random_search(
            sim_random, budget=budget, x_min=CONFIG.x_min, x_max=CONFIG.x_max, seed=seed
        )

        errors_bo.append(abs(result_bo.best_x - CONFIG.peak_position))
        errors_random.append(abs(result_random.best_x - CONFIG.peak_position))

    assert sum(errors_bo) / len(errors_bo) <= sum(errors_random) / len(errors_random)
