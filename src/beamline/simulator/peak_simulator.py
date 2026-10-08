"""Simulador 1D do caso cientifico minimo (spec secao 3).

Funcao objetivo sintetica: I(x) = intensidade medida, com um pico escondido
numa gaussiana sobre um baseline, mais ruido gaussiano opcional. Nao e uma
simulacao de fisica de beamline real -- e um stand-in sintetico, parametrizavel,
usado para comparar estrategias de decisao (grid/random/BO) sob o mesmo
orcamento de medicoes.

Por padrao os parametros reproduzem a ordem de grandeza do exemplo da secao 3
do spec (peak perto de x=68, I(peak) perto de 0.9, baseline perto de 0.1).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class PeakSimulatorConfig:
    """Parametros da funcao objetivo sintetica."""

    peak_position: float = 68.0
    peak_amplitude: float = 0.82
    peak_width: float = 6.0
    baseline: float = 0.08
    noise_std: float = 0.01
    x_min: float = 0.0
    x_max: float = 100.0


class PeakSimulator:
    """Simulador sintetico de um experimento 1D com um pico escondido.

    I(x) = baseline + amplitude * exp(-(x - peak)^2 / (2 * width^2)) + ruido

    E determinístico para uma dada seed (RNG proprio), permitindo
    reprodutibilidade de testes e comparacoes entre estrategias.
    """

    def __init__(self, config: PeakSimulatorConfig | None = None, seed: int | None = None):
        self.config = config or PeakSimulatorConfig()
        self._rng = np.random.default_rng(seed)
        self.measurement_count = 0
        self.history: list[tuple[float, float]] = []

    def true_intensity(self, x: float) -> float:
        """Valor "verdadeiro" (sem ruido) da funcao objetivo em x."""
        cfg = self.config
        gaussian = cfg.peak_amplitude * np.exp(
            -((x - cfg.peak_position) ** 2) / (2 * cfg.peak_width ** 2)
        )
        return float(cfg.baseline + gaussian)

    def measure(self, x: float) -> float:
        """Realiza uma 'medicao' em x: valor verdadeiro + ruido gaussiano.

        Cada chamada incrementa measurement_count e grava em history --
        usado pelas estrategias de decisao para contar o numero real de
        aquisicoes gasto (metrica number_of_measurements, secao 19 do spec).
        """
        cfg = self.config
        if not (cfg.x_min <= x <= cfg.x_max):
            raise ValueError(
                f"x={x} fora do intervalo permitido [{cfg.x_min}, {cfg.x_max}]"
            )
        noise = self._rng.normal(0.0, cfg.noise_std) if cfg.noise_std > 0 else 0.0
        value = self.true_intensity(x) + noise
        self.measurement_count += 1
        self.history.append((x, value))
        return float(value)

    def reset(self) -> None:
        self.measurement_count = 0
        self.history.clear()
