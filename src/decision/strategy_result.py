"""Tipo de resultado comum para as 3 estrategias de decisao do MVP
(grid, random, bayesian optimization) -- usado pela comparacao real
(secao 19 do spec: number_of_measurements, objective_error, convergence_time).
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class StrategyResult:
    strategy_name: str
    measurements_x: list[float] = field(default_factory=list)
    measurements_y: list[float] = field(default_factory=list)
    best_x: float = 0.0
    best_y: float = float("-inf")
    number_of_measurements: int = 0
    convergence_time_seconds: float = 0.0
    objective_error: float | None = None
    """|best_x - true_peak_position|, preenchido pela comparacao (que conhece
    a config do simulador); a estrategia em si nao tem acesso ao peak real."""

    def record(self, x: float, y: float) -> None:
        self.measurements_x.append(x)
        self.measurements_y.append(y)
        self.number_of_measurements += 1
        if y > self.best_y:
            self.best_y = y
            self.best_x = x

    def to_dict(self) -> dict:
        return {
            "strategy_name": self.strategy_name,
            "number_of_measurements": self.number_of_measurements,
            "best_x": self.best_x,
            "best_y": self.best_y,
            "objective_error": self.objective_error,
            "convergence_time_seconds": self.convergence_time_seconds,
            "measurements_x": self.measurements_x,
            "measurements_y": self.measurements_y,
        }
