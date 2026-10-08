# Changelog

Formato baseado em [Keep a Changelog](https://keepachangelog.com/pt-BR/1.0.0/),
versionamento [SemVer](https://semver.org/lang/pt-BR/).

## [0.1.0] - 2026-10-08

### Adicionado

- `PeakSimulator`: função objetivo sintética 1D (gaussiana + ruído) com pico escondido parametrizável,
  reproduzindo o caso científico mínimo da spec (seção 3).
- `SimulatedMotor`/`SimulatedDetector`: devices construídos com a biblioteca `ophyd-async` real
  (`StandardReadable`, `soft_signal_rw`, `soft_signal_r_and_setter`), ligados ao simulador.
- `point_measurement_plan`/`list_scan_plan`: planos Bluesky reais, executados por um `bluesky.RunEngine`
  real contra os devices simulados.
- Estratégias de decisão: `grid.py` (grid scan determinístico), `random_search.py` (seed fixa),
  `bayesian_optimization.py` (Gaussian Process via scikit-learn + Expected Improvement).
- `experiments/run_comparison.py`: script de comparação real das 3 estratégias sob o mesmo orçamento.
- `src/persistence/run_store.py`: persistência via `tiled` real (modo embedded, catálogo SQLite) com
  fallback local documentado (`runs/experiment_NNNNN/`) quando o Tiled não está disponível.
- `src/metrics/report.py`: geração de relatório markdown com números medidos (`experiments/report.md`).
- 22 testes reais (`tests/`): simulador, integração Bluesky+Ophyd-Async, estratégias de decisão,
  comparação e persistência — sem mock do comportamento central.
- README, ROADMAP, WORKLOG, LICENSE (MIT), `.gitignore`, `pyproject.toml`/`requirements.txt`.

### Corrigido

- Bug de reparenting em `SimulatedDetector`: guardar o `SimulatedMotor` como atributo simples fazia o
  `Device.__setattr__` do `ophyd-async` reatribuir seu `.parent`, fazendo `bluesky.plan_stubs.
  trigger_and_read` ignorá-lo via `separate_devices`/`ancestry`. Corrigido guardando a referência com
  `object.__setattr__`.
- Falha de inicialização do Tiled real (`UnicodeDecodeError` no subprocesso de `catalog init`) em paths do
  Windows com caracteres acentuados (o path real deste projeto contém "Automação"). Corrigido forçando
  `PYTHONUTF8=1`/`PYTHONIOENCODING=utf-8` antes da chamada ao Tiled.
