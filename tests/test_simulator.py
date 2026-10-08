"""Testes reais do PeakSimulator -- sem mock da logica central.

Verifica que o simulador converge para o pico configurado (caso cientifico
minimo da spec, secao 3: peak ~ 68) tanto no valor "verdadeiro" (sem ruido)
quanto numa estimativa por grid denso com ruido.
"""

from __future__ import annotations

import numpy as np

from src.beamline.simulator.peak_simulator import PeakSimulator, PeakSimulatorConfig


def test_true_intensity_peaks_at_configured_position():
    config = PeakSimulatorConfig(peak_position=68.0, peak_amplitude=0.82, peak_width=6.0)
    sim = PeakSimulator(config=config, seed=0)

    xs = np.linspace(0, 100, 2001)
    values = [sim.true_intensity(x) for x in xs]
    best_x = xs[int(np.argmax(values))]

    assert abs(best_x - 68.0) < 0.1


def test_true_intensity_matches_spec_example_shape():
    """Reproduz a forma do exemplo da secao 3: intensidade baixa longe do pico,
    alta perto de x=68, com refinamento em [65, 72] mostrando o maximo."""
    config = PeakSimulatorConfig(peak_position=68.0, peak_amplitude=0.82, peak_width=6.0, baseline=0.08)
    sim = PeakSimulator(config=config, seed=0)

    far_values = [sim.true_intensity(x) for x in (10, 30, 50, 90)]
    near_peak = sim.true_intensity(68)

    assert all(v < 0.3 for v in far_values)
    assert near_peak > 0.8
    assert near_peak > max(far_values)


def test_measure_is_deterministic_given_seed():
    config = PeakSimulatorConfig()
    sim_a = PeakSimulator(config=config, seed=42)
    sim_b = PeakSimulator(config=config, seed=42)

    values_a = [sim_a.measure(x) for x in (10, 30, 50, 68, 90)]
    values_b = [sim_b.measure(x) for x in (10, 30, 50, 68, 90)]

    assert values_a == values_b


def test_measure_counts_and_history():
    sim = PeakSimulator(seed=1)
    assert sim.measurement_count == 0
    sim.measure(10)
    sim.measure(20)
    assert sim.measurement_count == 2
    assert sim.history == [(10, sim.history[0][1]), (20, sim.history[1][1])]


def test_measure_rejects_out_of_bounds():
    config = PeakSimulatorConfig(x_min=0.0, x_max=100.0)
    sim = PeakSimulator(config=config, seed=0)
    try:
        sim.measure(150.0)
        raised = False
    except ValueError:
        raised = True
    assert raised


def test_dense_grid_recovers_peak_within_noise_tolerance():
    """Grid denso + ruido realista ainda deve localizar o pico dentro de uma
    tolerancia razoavel -- sanity check de que o simulador e "aprendivel"."""
    config = PeakSimulatorConfig(peak_position=68.0, noise_std=0.01)
    sim = PeakSimulator(config=config, seed=7)

    xs = np.linspace(0, 100, 101)
    ys = [sim.measure(float(x)) for x in xs]
    best_x = xs[int(np.argmax(ys))]

    assert abs(best_x - 68.0) <= 2.0
