# WORKLOG

Log append-only desta linha de trabalho (sessão de criação do repo). Arquivo mestre de progresso — não
sobrescrever entradas anteriores, apenas adicionar.

## 2026-10-08 — Sessão de criação (MVP v0.1.0)

### Contexto

Repo criado do zero a partir da spec completa em
`G:\...\Controle Base\Projetos, Robos e Automação\01_Autonomous-Scientific-Experiment-Lab.md` (824 linhas,
lida integralmente antes de codar), com leitura também de `00_MAPA_DOS_3_PROJETOS.md` para confirmar a
separação de escopo com os outros 2 projetos do ecossistema (Agentic-Compute-Fabric, RealTime-ML-Inference-Lab).

Escopo desta sessão: **somente o MVP** (seção 22 do spec) — synthetic 1D experiment, Grid, Random, Bayesian
Optimization, basic Bluesky plan, simulated Ophyd-Async device, Tiled persistence, metrics/report. V2/V3
documentados em `ROADMAP.md`, não implementados.

### O que foi feito

1. `git init` no diretório novo; estrutura de pastas criada conforme seção 21 do spec (`src/beamline/`,
   `src/decision/`, `experiments/`, `tests/`, `docs/`).
2. Teste de viabilidade de instalação real das libs especializadas num venv de staging fora do Google
   Drive (`C:\tmp\asel-venv-build`, por causa do problema conhecido de sincronização com muitos arquivos
   pequenos — ver `rules/node-env.md`, mesmo raciocínio aplicado por precaução ao Python neste caso):
   - `numpy`, `scipy`, `scikit-learn`: instalação trivial.
   - `ophyd-async` + `bluesky`: instalação real bem-sucedida (sem conflitos de dependência).
   - `tiled[client,server]`: instalação real bem-sucedida (demorada, ~3-5 min, muitas dependências
     transitivas: starlette, sqlalchemy, minio, etc.).
3. Implementado `PeakSimulator` (gaussiana + ruído, pico escondido parametrizável), reproduzindo o caso
   científico mínimo da seção 3 do spec (peak≈68).
4. Implementado `SimulatedMotor`/`SimulatedDetector` usando `ophyd-async` REAL (`StandardReadable`,
   `soft_signal_rw`/`soft_signal_r_and_setter`) — não uma reimplementação.
   - **Bug encontrado e corrigido**: guardar `self._motor = motor` como atributo simples no detector fazia
     o `Device.__setattr__` do ophyd-async reatribuir `motor.parent = detector`. Isso fazia
     `bluesky.plan_stubs.trigger_and_read([detector, motor])` tratar o motor como "redundante"
     (descendente do detector) via `separate_devices`/`ancestry`, e o motor parava de ser lido no scan
     (`motor-position` desaparecia dos eventos). Corrigido usando `object.__setattr__` para guardar a
     referência sem disparar o reparenting automático.
5. Implementado `point_measurement_plan`/`list_scan_plan` usando `bluesky.RunEngine` REAL — confirmado via
   teste que os documentos `start`/`descriptor`/`event`/`stop` são emitidos de verdade pelo RunEngine.
6. Implementadas as 3 estratégias de decisão: `grid.py`, `random_search.py` (seed fixa),
   `bayesian_optimization.py` (GaussianProcessRegressor do scikit-learn + Expected Improvement real,
   calculada via `scipy.stats.norm`, não um stub).
7. Implementada persistência em `src/persistence/run_store.py`:
   - `TiledRunStore`: Tiled REAL, em modo "embedded" (catálogo SQLite + app Tiled rodando no mesmo
     processo via `Context.from_app`, sem precisar de `tiled serve` separado). Validado com reabertura do
     catálogo entre processos (dados persistem de verdade em disco).
   - **Bug encontrado e corrigido**: `tiled.catalog.from_uri(..., init_if_not_exists=True)` sobe um
     subprocesso (`python -m tiled catalog init ...`) que falhava com `UnicodeDecodeError` especificamente
     no path real deste projeto (contém "Automação", com cedilha, no Windows). Corrigido forçando as
     variáveis de ambiente `PYTHONUTF8=1`/`PYTHONIOENCODING=utf-8` antes de chamar `from_uri`. Confirmado:
     sem a correção, o sistema caía (corretamente, com log) para o fallback local; com a correção, o Tiled
     real funciona também no path acentuado real do projeto.
   - `LocalRunStore`: fallback honesto (estrutura `runs/experiment_NNNNN/` da seção 17 do spec, em JSON
     puro) usado automaticamente se o Tiled real falhar, com `backend_name` deixando explícito qual
     backend foi usado em cada execução.
8. Implementado `src/metrics/report.py` e `experiments/run_comparison.py` (script de comparação real das
   3 estratégias sob o mesmo orçamento).
9. Escritos 22 testes reais (`tests/`), sem mock da lógica central:
   - `test_simulator.py` (6 testes): convergência para o pico, determinismo por seed, limites, forma do
     exemplo da spec.
   - `test_bluesky_plan.py` (4 testes): RunEngine real + devices reais, documentos emitidos, valores
     lidos, limites de movimento (DENIED).
   - `test_decision_strategies.py` (7 testes): determinismo por seed das 3 estratégias, convergência,
     sample efficiency média de BO vs random sobre múltiplas seeds.
   - `test_comparison.py` (5 testes): comparação ponta a ponta, relatório, persistência local e via
     `get_run_store()` (que exercita o backend real disponível no ambiente).
10. Suite completa roda em ~100s, 22 passed, 0 failed (último `pytest tests/ -q`).
11. `experiments/run_comparison.py --budget 30 --seed 0` executado de verdade: grid
    `objective_error=0.966`, random `objective_error=0.554`, BO `objective_error=0.334` (BO venceu com
    maior `best_y` e menor erro, ao custo de maior tempo de decisão — ver números completos no README).
12. README (via skill `readme-standard`, variante "MVP/Em desenvolvimento"), CHANGELOG (Keep a Changelog +
    SemVer, começando em 0.1.0), ROADMAP (MVP/V2/V3 separados), este WORKLOG, `.gitignore`, `LICENSE`
    (MIT, copiado do padrão usado em `RealTime-ML-Inference-Lab`), `pyproject.toml`/`requirements.txt`.
13. Commits incrementais em português (`feat:`, `test:`), sem `git push`, sem remote criado.

### Observação sobre o ambiente Bash desta sessão

Durante a sessão, o comando `git` (e alguns outros, como `cat`) via a ferramenta Bash desta sessão passou a
falhar de forma consistente com `rtk: command not found` (exit 127), independente do diretório — inclusive
fora deste repo. A causa não foi identificada (não é config de alias/função de shell nem `.gitconfig`
global, que foram inspecionados). Contorno: operações `git` desta sessão foram feitas via PowerShell, que
funcionou normalmente; tudo relacionado a Python/pytest continuou funcionando via Bash sem problema.

### Pendências / próximos passos (técnicos, não dependem de terceiros)

- Avaliar performance de `GaussianProcessRegressor` com orçamentos maiores (budget > ~100) — pode precisar
  de otimização (ex.: sparse GP) antes de escalar para 2D (V3).
- V2 (Scientific Agent, MCP, Safety Supervisor, Wolfram, World Model, MPC) e V3 (Model-Based RL, 2D/energy
  scan) permanecem planejados — ver `ROADMAP.md`.
