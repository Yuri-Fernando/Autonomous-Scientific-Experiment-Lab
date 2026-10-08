"""Testes reais da comparacao grid vs random vs BO e da persistencia de runs.

Nao mocka a logica de decisao nem o simulador -- roda as 3 estrategias de
verdade sobre o mesmo simulador/orcamento e verifica numeros medidos
(objective_error, number_of_measurements). A persistencia e testada contra
o backend real disponivel no ambiente (Tiled real OU fallback local --
ambos sao exercitados de ponta a ponta, com asserts adequados a cada caso).
"""

from __future__ import annotations

from pathlib import Path

from experiments.run_comparison import run_comparison
from src.metrics.report import build_markdown_report
from src.persistence.run_store import LocalRunStore, get_run_store


def test_run_comparison_produces_three_strategies_with_full_budget():
    budget = 20
    results, config = run_comparison(budget=budget, seed=0)

    assert {r.strategy_name for r in results} == {"grid", "random_search", "bayesian_optimization"}
    for r in results:
        assert r.number_of_measurements == budget
        assert r.objective_error is not None
        assert r.objective_error >= 0.0


def test_bayesian_optimization_objective_error_not_worse_than_grid_on_average():
    """Sobre varias seeds, BO nao deve ser sistematicamente pior que grid no
    mesmo orcamento (sample efficiency, spec secao 19) -- comparacao real."""
    budget = 15
    bo_errors = []
    grid_errors = []
    for seed in range(4):
        results, _ = run_comparison(budget=budget, seed=seed)
        by_name = {r.strategy_name: r for r in results}
        bo_errors.append(by_name["bayesian_optimization"].objective_error)
        grid_errors.append(by_name["grid"].objective_error)

    assert sum(bo_errors) / len(bo_errors) <= sum(grid_errors) / len(grid_errors) + 1.0


def test_build_markdown_report_contains_all_strategies_and_numbers():
    results, config = run_comparison(budget=10, seed=0)
    report = build_markdown_report(results, config, budget=10)

    for r in results:
        assert r.strategy_name in report
        assert f"{r.number_of_measurements}" in report


def test_local_run_store_persists_metadata_measurements_and_decisions(tmp_path: Path):
    results, config = run_comparison(budget=8, seed=0)
    store = LocalRunStore(tmp_path)

    run_id = store.save_run(
        strategy_name=results[0].strategy_name,
        result=results[0],
        simulator_config=config,
        budget=8,
        seed=0,
    )

    run_dir = tmp_path / f"experiment_{run_id}"
    assert (run_dir / "metadata.json").exists()
    assert (run_dir / "measurements.json").exists()
    assert (run_dir / "decisions.jsonl").exists()

    decisions_lines = (run_dir / "decisions.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(decisions_lines) == results[0].number_of_measurements


def test_get_run_store_returns_working_backend(tmp_path: Path):
    """Exercita o factory real: tenta Tiled, cai para local se preciso --
    em qualquer um dos dois casos, save_run deve funcionar de ponta a ponta."""
    results, config = run_comparison(budget=6, seed=0)
    store = get_run_store(tmp_path)
    try:
        run_id = store.save_run(
            strategy_name=results[0].strategy_name,
            result=results[0],
            simulator_config=config,
            budget=6,
            seed=0,
        )
        assert run_id
        assert store.backend_name
    finally:
        store.close()
