# 🔬 Autonomous Scientific Experiment Lab — closed-loop experimentation sintetica (MVP)

### Python 3.10 · Bluesky · Ophyd-Async · Tiled · scikit-learn (Gaussian Process) · NumPy/SciPy

![status](https://img.shields.io/badge/status-MVP%20t%C3%A9cnico%20funcional-c8742a) ![testes](https://img.shields.io/badge/testes-22%20passando-0a8a0a) ![versão](https://img.shields.io/badge/vers%C3%A3o-v0.1.0-4a5563) ![license](https://img.shields.io/badge/license-MIT-4a5563)

---

## Status

🟡 **MVP técnico funcional — núcleo validado com 22 testes reais, sem mock da logica central.**

O MVP descrito na seção 22 do spec original (`01_Autonomous-Scientific-Experiment-Lab.md`) está implementado
e testado: simulador 1D sintético, device Ophyd-Async real, plano Bluesky real, 3 estratégias de decisão
(grid/random/Bayesian Optimization), persistência via Tiled real (com fallback local honesto) e relatório de
métricas. O que está **fora** deste MVP (Scientific Agent, MCP, Safety Supervisor, Wolfram, World Model, MPC,
Model-Based RL, 2D/energy scan) está documentado em [`ROADMAP.md`](ROADMAP.md) como V2/V3, não implementado,
seguindo a seção 25 do spec ("Status real: planejado/arquitetado, não alegar como implementado até validação").

---

## Descrição / Contexto

Laboratório virtual de experimentação científica autônoma: em vez de um pesquisador decidir manualmente cada
próxima medição, o sistema observa, analisa e decide autonomamente qual deve ser a próxima aquisição, dado um
orçamento de medições. É uma peça de portfólio (AI for Science / Autonomous Experimentation), não uma
instalação real de beamline de síncrotron — todo o experimento é **simulado/sintético**.

Projeto independente dentro do ecossistema de 3 projetos do autor (ver `00_MAPA_DOS_3_PROJETOS.md`): este
repo responde apenas "**qual experimento deve acontecer a seguir?**" — não incorpora scheduling de
máquinas/GPU (isso pertence a outro projeto do ecossistema, `Agentic-Compute-Fabric`).

## 🎯 Objetivo

- Localizar um pico escondido numa função objetivo sintética 1D com o menor número de medições possível,
  mantendo erro aceitável (caso científico mínimo da spec, seção 3).
- Comparar quantitativamente estratégias de decisão (grid scan tradicional, random search, Bayesian
  Optimization) sob o mesmo orçamento de medições.
- Usar, onde viável, as bibliotecas reais do ecossistema de experimentação científica (Bluesky, Ophyd-Async,
  Tiled) em vez de reimplementar suas interfaces.

## 🔬 Linha de Pesquisa / Desenvolvimento

AI for Science · Autonomous Experimentation · Bayesian Optimization · Sequential Decision Making ·
FAIR/Provenance para dados experimentais.

---

## 🏗️ Arquitetura (MVP)

```text
   PeakSimulator (gaussiana + ruido, pico escondido)
          │
          ▼
   SimulatedMotor (ophyd-async real, soft signal)
          │
          ▼
   SimulatedDetector (ophyd-async real, trigger() → simulator.measure(x))
          │
          ▼
   RunEngine (bluesky real) executa scan_plans.py
          │
          ▼
   grid.py / random_search.py / bayesian_optimization.py
   (cada estrategia chama simulator.measure(x) diretamente,
    respeitando um orcamento fixo de medicoes)
          │
          ▼
   run_store.py → Tiled real (embedded) OU fallback local
          │
          ▼
   metrics/report.py → experiments/report.md
```

| Módulo | Função | Teste |
|---|---|---|
| `src/beamline/simulator/peak_simulator.py` | função objetivo sintética (gaussiana + ruído) | `tests/test_simulator.py` |
| `src/beamline/devices/simulated_devices.py` | `SimulatedMotor`/`SimulatedDetector` (ophyd-async real) | `tests/test_bluesky_plan.py` |
| `src/beamline/bluesky_plans/scan_plans.py` | planos reais (`bluesky.RunEngine` real) | `tests/test_bluesky_plan.py` |
| `src/decision/grid.py` | grid scan determinístico | `tests/test_decision_strategies.py` |
| `src/decision/random_search.py` | busca aleatória com seed fixa | `tests/test_decision_strategies.py` |
| `src/decision/bayesian_optimization.py` | GP (scikit-learn) + Expected Improvement | `tests/test_decision_strategies.py` |
| `src/persistence/run_store.py` | Tiled real (embedded) + fallback local | `tests/test_comparison.py` |
| `src/metrics/report.py` | relatório markdown com números medidos | `tests/test_comparison.py` |
| `experiments/run_comparison.py` | script de comparação ponta a ponta | `tests/test_comparison.py` |

## ⚙️ Funcionamento

1. `PeakSimulator` representa `I(x)` com um pico escondido perto de `x=68` (parametrizável).
2. `SimulatedMotor`/`SimulatedDetector` (devices Ophyd-Async reais) encapsulam o simulador atrás da interface
   `Movable`/`Triggerable`/`Readable` do protocolo `bluesky`.
3. `point_measurement_plan`/`list_scan_plan` são planos Bluesky reais executados por um `RunEngine` real,
   produzindo documentos `start`/`descriptor`/`event`/`stop` de verdade.
4. Cada estratégia de decisão (`grid`, `random_search`, `bayesian_optimization`) recebe um orçamento fixo de
   medições e chama `simulator.measure(x)` repetidamente, decidindo o próximo `x` de forma determinística
   (grid), aleatória com seed fixa (random) ou guiada por um Gaussian Process + Expected Improvement (BO).
5. `experiments/run_comparison.py` roda as 3 estratégias contra o **mesmo** simulador/orçamento, calcula
   `objective_error` (distância ao pico real) e persiste cada run via `get_run_store()`.
6. `metrics/report.py` escreve `experiments/report.md` com os números medidos (não inventados).

---

## 🧪 Rigor: lib real vs. interface compatível (honestidade de implementação)

| Componente | O que é de fato | Evidência |
|---|---|---|
| **Bluesky** | Lib real (`bluesky==1.15.1`), `RunEngine` real executando os planos reais | `tests/test_bluesky_plan.py` verifica os documentos `start/descriptor/event/stop` emitidos pelo RunEngine de verdade |
| **Ophyd-Async** | Lib real (`ophyd-async==0.13.0`), `StandardReadable`, `soft_signal_rw`/`soft_signal_r_and_setter` reais | Mesmo teste acima; devices usam backend "soft" (não há EPICS/Tango real por trás — é o backend de simulação da própria lib, documentado como tal) |
| **Tiled** | Lib real (`tiled[client,server]==0.2.18`), usada em **modo embedded**: o catálogo SQLite e o app Tiled rodam dentro do mesmo processo Python (via `Context.from_app`), sem subir `tiled serve` como processo separado | `tests/test_comparison.py::test_get_run_store_returns_working_backend`; validado também com reabertura do catálogo entre processos |
| **scikit-learn / scipy** | Libs reais, `GaussianProcessRegressor` + Expected Improvement de verdade (sem stub) | `tests/test_decision_strategies.py` |

Uma dificuldade real encontrada e corrigida nesta sessão: o `Device.__setattr__` do ophyd-async reatribui
automaticamente o `.parent` de qualquer atributo que seja um `Device` — ao guardar o motor como atributo
simples no detector (`self._motor = motor`), o motor virava filho do detector e o `bluesky.plan_stubs.
trigger_and_read([detector, motor])` passava a ignorá-lo (via `separate_devices`/`ancestry`). Corrigido
usando `object.__setattr__` para guardar a referência sem reparentar (ver `src/beamline/devices/
simulated_devices.py`). Outra dificuldade: a inicialização do Tiled real sobe um subprocesso que falhava
com `UnicodeDecodeError` no path real deste projeto (que contém "Automação", com cedilha, no Windows);
corrigido forçando `PYTHONUTF8=1`/`PYTHONIOENCODING=utf-8` antes da chamada (ver `src/persistence/
run_store.py`).

---

## 📊 Resultados (medidos nesta sessão)

Execução real de `experiments/run_comparison.py --budget 30 --seed 0` contra o simulador configurado com
pico em `x=68.0`, amplitude `0.82`, largura `6.0`, baseline `0.08`, ruído gaussiano `std=0.01`:

| Estratégia | n_measurements | best_x | best_y | objective_error | convergence_time_s |
|---|---|---|---|---|---|
| grid | 30 | 68.966 | 0.8882 | 0.966 | 0.0003 |
| random_search | 30 | 68.554 | 0.8919 | 0.554 | 0.0004 |
| bayesian_optimization | 30 | 68.334 | 0.9124 | 0.334 | 1.5005 |

`objective_error = |best_x - peak_position real|`. Com este orçamento e esta seed, BO encontrou o ponto com
maior intensidade medida (`best_y`) e o menor erro em relação ao pico real, ao custo de um tempo de decisão
maior (ajuste do Gaussian Process a cada iteração). `tests/test_decision_strategies.py::
test_bayesian_optimization_is_at_least_as_sample_efficient_as_random_on_average` e `tests/test_comparison.py::
test_bayesian_optimization_objective_error_not_worse_than_grid_on_average` verificam esse comportamento de
forma mais robusta, em média sobre várias seeds (não um único resultado sortudo).

Estes números são reproduzíveis rodando o comando acima; não são valores fixos documentados a priori.

## 🛠️ Tecnologias

- **Linguagem:** Python 3.10
- **Experimentação científica:** Bluesky, Ophyd-Async
- **Persistência/dados:** Tiled (modo embedded), SQLite
- **Decisão/otimização:** scikit-learn (`GaussianProcessRegressor`), SciPy (`norm` para Expected Improvement), NumPy
- **Testes:** pytest

---

## 🗺️ Roadmap

Ver [`ROADMAP.md`](ROADMAP.md) para a separação completa MVP / V2 / V3, copiada da estrutura do spec original.

- **MVP (esta sessão)** ✅ Concluído — simulador 1D, grid/random/BO, device Ophyd-Async real, plano Bluesky
  real, persistência Tiled real (com fallback), relatório de métricas. Evidência: 22 testes passando.
- **V2** ⏳ Planejado — Scientific Agent, MCP, Safety Supervisor, Wolfram, verificação, World Model, MPC.
- **V3** ⏳ Planejado — Model-Based RL, mapeamento 2D, energy scan, sensores ruidosos, streaming online,
  FAIR metadata mais rico, dashboard.

## 🕓 Histórico e Mudanças

Ver [`CHANGELOG.md`](CHANGELOG.md) e [`WORKLOG.md`](WORKLOG.md) (log desta sessão de criação).

| Versão | Data | O que mudou |
|---|---|---|
| v0.1.0 | 2026-10-08 | MVP inicial: simulador, decision strategies, Bluesky/Ophyd-Async reais, Tiled real/fallback, testes |

---

## ▶️ Como rodar localmente

Pré-requisitos: Python 3.10+. As dependências incluem libs que envolvem compilação/pacotes relativamente
pesados (scikit-learn, tiled); recomenda-se um virtualenv dedicado.

```bash
# criar e ativar um virtualenv (recomendado)
python -m venv .venv
.venv/Scripts/activate   # Windows
# ou: source .venv/bin/activate  # Linux/Mac

pip install -r requirements.txt

# rodar a suite de testes
pytest tests/ -q

# rodar a comparacao grid vs random vs Bayesian Optimization
python experiments/run_comparison.py --budget 30 --seed 0
```

Isso gera `experiments/report.md` (não versionado, gerado em tempo de execução) e persiste os runs em
`runs/` (também não versionado — contém o catálogo Tiled e/ou a estrutura local de fallback).

## 📁 Estrutura do repositório

```text
Autonomous-Scientific-Experiment-Lab/
├── README.md / CHANGELOG.md / ROADMAP.md / WORKLOG.md / LICENSE
├── pyproject.toml / requirements.txt
├── src/
│   ├── beamline/
│   │   ├── simulator/peak_simulator.py      # funcao objetivo sintetica
│   │   ├── devices/simulated_devices.py     # ophyd-async real
│   │   └── bluesky_plans/scan_plans.py      # bluesky real
│   ├── decision/
│   │   ├── grid.py / random_search.py / bayesian_optimization.py
│   │   └── strategy_result.py               # tipo de resultado comum
│   ├── persistence/run_store.py             # tiled real (embedded) + fallback local
│   └── metrics/report.py                    # relatorio markdown
├── experiments/
│   ├── run_comparison.py                    # script de comparacao
│   └── report.md                            # GERADO em runtime (gitignored)
├── tests/                                    # 22 testes reais (ver secao acima)
└── runs/                                     # GERADO em runtime (gitignored):
                                               #   catalogo Tiled + dados, ou
                                               #   fallback runs/experiment_NNNNN/
```

## ⚠️ Limitações

- Tudo é simulado/sintético — não há conexão com EPICS/Tango nem hardware real; os devices Ophyd-Async usam
  o backend "soft" da própria lib.
- A persistência via Tiled roda em modo embedded (processo único), não como um serviço `tiled serve`
  separado com múltiplos clientes concorrentes — adequado ao escopo de um script/CLI, não a um ambiente de
  produção multiusuário.
- V2/V3 (Scientific Agent, MCP, Safety Supervisor, World Model, MPC, Model-Based RL, 2D/energy scan) **não
  estão implementados** nesta sessão — ver seção "Status real" do spec original e `ROADMAP.md`.
- O orçamento de medições e os parâmetros do simulador usados nos números da seção "Resultados" são os
  valores default; resultados variam com seed/orçamento (os testes cobrem essa variação via múltiplas
  seeds, não um único resultado isolado).

## Status

🟡 MVP técnico funcional. Núcleo (simulador, devices, planos, estratégias, persistência, relatório) validado
por 22 testes reais, sem mock do comportamento central. V2/V3 permanecem planejados/arquitetados, não
implementados.

## Contexto / Observações

Peça de portfólio pessoal (AI for Science / Autonomous Experimentation), não afiliada a nenhuma instalação
real de síncrotron/beamline. Nenhum número de "produção", "clientes" ou "escala" é alegado — todas as
métricas desta página vêm de execuções reais desta sessão (`experiments/run_comparison.py`, `pytest`).

## 🔗 Projetos Relacionados

| Projeto | Relação |
|---|---|
| `Agentic-Compute-Fabric` (Jarvis) | Orquestra "quem executa onde" — não incorporado por este projeto |
| `RealTime-ML-Inference-Lab` | Serve inferência de modelos quando necessário — não incorporado por este projeto |

Ver `00_MAPA_DOS_3_PROJETOS.md` (fora deste repo) para o mapa completo do ecossistema.

## 🤖 Autor

**Yuri Fernando Dubbern**

Engenharia Elétrica · Ciência da Computação · Inteligência Artificial ·
Sistemas Embarcados · Projeto de Hardware · Pesquisa e Desenvolvimento

[LinkedIn](https://www.linkedin.com/in/yuridubbern) · [GitHub](https://github.com/Yuri-Fernando) · [Lattes](http://lattes.cnpq.br/7151392692642166) · [Linktree](https://linktr.ee/yuri.f.dubbern)

## Licença

MIT — ver [LICENSE](LICENSE).
