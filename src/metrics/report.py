"""Geracao de relatorio de metricas (spec secao 19 e item "metrics/report"
do MVP, secao 22).

Recebe os `StrategyResult` de cada estrategia (grid/random/BO), calcula
`objective_error` em relacao ao pico real do simulador e escreve um
`report.md` com os numeros medidos (nunca inventados -- apenas o que foi
de fato calculado a partir dos `StrategyResult`).
"""

from __future__ import annotations

from pathlib import Path

from src.beamline.simulator.peak_simulator import PeakSimulatorConfig
from src.decision.strategy_result import StrategyResult


def compute_objective_errors(
    results: list[StrategyResult], true_peak: float
) -> None:
    """Preenche `objective_error = |best_x - true_peak|` em cada resultado (in-place)."""
    for r in results:
        r.objective_error = abs(r.best_x - true_peak)


def build_markdown_report(
    results: list[StrategyResult],
    config: PeakSimulatorConfig,
    budget: int,
) -> str:
    lines: list[str] = []
    lines.append("# Relatorio de comparacao -- grid vs random vs Bayesian Optimization")
    lines.append("")
    lines.append(
        "Experimento sintetico 1D (spec secao 3): pico escondido em "
        f"`x={config.peak_position}`, amplitude `{config.peak_amplitude}`, "
        f"largura `{config.peak_width}`, baseline `{config.baseline}`, "
        f"ruido gaussiano std `{config.noise_std}`."
    )
    lines.append("")
    lines.append(f"Orcamento de medicoes por estrategia: **{budget}**.")
    lines.append("")
    lines.append(
        "| Estrategia | n_measurements | best_x | best_y | objective_error | convergence_time_s |"
    )
    lines.append("|---|---|---|---|---|---|")
    for r in results:
        lines.append(
            f"| {r.strategy_name} | {r.number_of_measurements} | {r.best_x:.3f} | "
            f"{r.best_y:.4f} | {r.objective_error:.3f} | {r.convergence_time_seconds:.4f} |"
        )
    lines.append("")
    lines.append(
        "`objective_error` = `|best_x encontrado - peak_position real do simulador|`. "
        "`convergence_time_seconds` mede o tempo de parede gasto pela logica de decisao "
        "(nao inclui I/O de persistencia)."
    )
    lines.append("")
    lines.append(
        "Estes numeros sao medidos a cada execucao (ver `experiments/run_comparison.py` "
        "e `tests/test_comparison.py`), nao sao valores fixos documentados a priori."
    )
    return "\n".join(lines) + "\n"


def write_report(
    results: list[StrategyResult],
    config: PeakSimulatorConfig,
    budget: int,
    output_path: Path,
) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    content = build_markdown_report(results, config, budget)
    output_path.write_text(content, encoding="utf-8")
    return output_path
