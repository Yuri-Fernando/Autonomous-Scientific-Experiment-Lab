"""Script de comparacao real: grid vs random vs Bayesian Optimization.

Roda as 3 estrategias contra o MESMO simulador configurado com os MESMOS
parametros, com o MESMO orcamento de medicoes, mede numeros reais
(number_of_measurements, objective_error, convergence_time) e persiste o
run (via Tiled real, com fallback local honesto -- ver `src/persistence/`)
mais um relatorio em `experiments/report.md`.

Uso:
    python experiments/run_comparison.py [--budget 30] [--seed 0]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.beamline.simulator.peak_simulator import PeakSimulator, PeakSimulatorConfig  # noqa: E402
from src.decision.bayesian_optimization import run_bayesian_optimization  # noqa: E402
from src.decision.grid import run_grid_scan  # noqa: E402
from src.decision.random_search import run_random_search  # noqa: E402
from src.metrics.report import compute_objective_errors, write_report  # noqa: E402
from src.persistence.run_store import get_run_store  # noqa: E402


def run_comparison(budget: int = 30, seed: int = 0) -> list:
    config = PeakSimulatorConfig()

    sim_grid = PeakSimulator(config=config, seed=seed)
    sim_random = PeakSimulator(config=config, seed=seed)
    sim_bo = PeakSimulator(config=config, seed=seed)

    result_grid = run_grid_scan(sim_grid, budget, x_min=config.x_min, x_max=config.x_max)
    result_random = run_random_search(
        sim_random, budget, x_min=config.x_min, x_max=config.x_max, seed=seed
    )
    result_bo = run_bayesian_optimization(
        sim_bo, budget, x_min=config.x_min, x_max=config.x_max, seed=seed
    )

    results = [result_grid, result_random, result_bo]
    compute_objective_errors(results, true_peak=config.peak_position)
    return results, config


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--budget", type=int, default=30)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--runs-dir",
        type=Path,
        default=REPO_ROOT / "runs",
        help="Diretorio base para persistencia dos runs.",
    )
    args = parser.parse_args()

    results, config = run_comparison(budget=args.budget, seed=args.seed)

    store = get_run_store(args.runs_dir)
    for result in results:
        run_id = store.save_run(
            strategy_name=result.strategy_name,
            result=result,
            simulator_config=config,
            budget=args.budget,
            seed=args.seed,
        )
        print(f"[{result.strategy_name}] run persistido: {run_id} (backend={store.backend_name})")

    report_path = REPO_ROOT / "experiments" / "report.md"
    write_report(results, config, args.budget, report_path)

    print()
    print(f"Relatorio escrito em: {report_path}")
    print()
    for r in results:
        print(
            f"{r.strategy_name:>22s} | n={r.number_of_measurements:3d} | "
            f"best_x={r.best_x:7.3f} | best_y={r.best_y:.4f} | "
            f"objective_error={r.objective_error:.3f} | "
            f"t={r.convergence_time_seconds:.4f}s"
        )


if __name__ == "__main__":
    main()
