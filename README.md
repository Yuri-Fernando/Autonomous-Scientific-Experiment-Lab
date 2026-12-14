# 🔬 Autonomous Scientific Experiment Lab — closed-loop de experimentação científica autônoma (MVP sintético)

### Python 3.10 · Bluesky · Ophyd-Async · Tiled · scikit-learn (Gaussian Process) · NumPy/SciPy

![status](https://img.shields.io/badge/status-MVP%20t%C3%A9cnico%20funcional-c8742a) ![testes](https://img.shields.io/badge/testes-22%20passando-0a8a0a) ![versão](https://img.shields.io/badge/vers%C3%A3o-v0.1.0-4a5563) ![license](https://img.shields.io/badge/license-MIT-4a5563)

---

## Status

🟡 **MVP técnico funcional — núcleo validado com 22 testes reais, sem mock da lógica central.**

O MVP descrito na seção 22 do spec original (`01_Autonomous-Scientific-Experiment-Lab.md`) está implementado
e testado: simulador 1D sintético, device Ophyd-Async real, plano Bluesky real, 3 estratégias de decisão
(grid/random/Bayesian Optimization), persistência via Tiled real (com fallback local honesto) e relatório de
métricas. O que está **fora** deste MVP — Scientific Agent, MCP Tool Layer, Safety Supervisor, Wolfram,
World Model, MPC, Model-Based RL, mapeamento 2D/energy scan — está documentado em [`ROADMAP.md`](ROADMAP.md)
como V2/V3, **não implementado**, seguindo a seção 25 do spec ("Status real: planejado/arquitetado, não
alegar como implementado até validação").

Não há CI configurado neste repositório nesta revisão (sem badge de CI, para não alegar o que não existe).

---

## Descrição / Contexto

Laboratório virtual de experimentação científica autônoma: em vez de um pesquisador decidir manualmente cada
próxima medição, o sistema observa, analisa e decide autonomamente qual deve ser a próxima aquisição, dado um
orçamento de medições. É uma peça de portfólio (AI for Science / Autonomous Experimentation), não uma
instalação real de beamline de síncrotron — todo o experimento é **simulado/sintético**: não há EPICS, Tango
ou hardware físico por trás de nenhum componente.

O nome do repositório é descritivo: um "laboratório" (conjunto de componentes que simulam um experimento),
"autônomo" (a decisão de qual medição fazer a seguir não é manual, é calculada por uma de três estratégias),
"closed-loop" (observação → decisão → nova observação, repetido até o orçamento se esgotar).

## 🧭 Origem do Projeto

Este repositório nasceu de uma especificação completa e extensa,
`01_Autonomous-Scientific-Experiment-Lab.md` (824 linhas), lida integralmente antes de qualquer código ser
escrito. O spec descreve uma arquitetura-alvo bem mais ambiciosa do que o que este repositório implementa
hoje — inclui um Scientific Agent que interpreta objetivos em linguagem natural, uma camada de ferramentas
MCP, um Safety Supervisor, verificação cruzada via Wolfram/SymPy, um World Model aprendido e controle
preditivo (MPC) sobre esse modelo. A seção 25 do próprio spec ("Status real") é explícita: nada deve ser
alegado como implementado sem validação real.

Antes de codar, também foi lido `00_MAPA_DOS_3_PROJETOS.md`, que descreve o ecossistema de 3 projetos
independentes do autor e a fronteira de responsabilidade entre eles. Esse mapa foi cruzado com o spec para
decidir o que entra e o que não entra neste repositório.

Conclusões que definiram o projeto, nessa ordem:

1. **Separar MVP de visão.** A seção 22 do spec define um MVP claro e pequeno (simulador 1D, grid/random/BO,
   um device e um plano reais, persistência real com fallback, relatório de métricas). Decidiu-se implementar
   **apenas** esse MVP nesta sessão, deixando Scientific Agent/MCP/Safety/World Model/MPC/RL explicitamente
   como V2/V3 — planejados e documentados, não implementados, não alegados como prontos.
2. **Não incorporar scheduling de máquinas.** O mapa dos 3 projetos deixa claro que decidir "quem executa
   onde" (seleção de harness, GPU, orquestração de agentes de código) pertence a `Agentic-Compute-Fabric`
   (Jarvis), não a este repositório. Este repositório responde apenas "**qual experimento deve acontecer a
   seguir?**" — nunca "em qual máquina/GPU isso deve rodar?".
3. **Não reimplementar serving de inferência.** Batching/serving de modelos (vLLM/Triton/CUDA) pertence a
   `RealTime-ML-Inference-Lab`, outro projeto do mesmo ecossistema. Este repositório usa `scikit-learn`
   diretamente, em processo, para o Gaussian Process — não há necessidade de um serviço de inferência
   separado nesta escala.
4. **Usar as bibliotecas reais do ecossistema de experimentação científica em vez de reimplementar suas
   interfaces.** Testada a instalação real de `bluesky`, `ophyd-async` e `tiled[client,server]` num venv de
   staging antes de decidir a abordagem (ver `WORKLOG.md`); confirmada a viabilidade, optou-se por usar essas
   libs de verdade (RunEngine real, StandardReadable real, catálogo Tiled real) em vez de simular suas
   interfaces — ponto central de honestidade técnica deste repositório (ver seção "Verificação / Modelagem").

Plano de fases com gates de evidência: **MVP** (gate: suite de testes real passando contra as libs reais,
sem mocks da lógica central — atingido, 22/22) → **V2** (gate: Scientific Agent/Safety/World Model
implementados e testados antes de serem chamados de prontos — não atingido, não iniciado) → **V3** (gate:
RL/2D/energy scan validados contra o World Model do V2 — depende de V2, não iniciado).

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

## 🏗️ Arquitetura

### Visão completa (arquitetura-alvo do spec original — não toda implementada)

O spec original descreve um laço fechado de experimentação autônoma em 7 etapas. O diagrama abaixo mostra
esse laço completo; a tabela logo depois marca, com honestidade, o que deste laço existe de fato neste MVP e
o que é apenas arquitetura-alvo (V2/V3).

```mermaid
flowchart LR
    obj["Scientific objective"] --> obs["Observation"] --> an["Analysis"] --> wm["World model"]
    wm --> dec["Decision"] --> saf["Safety"] --> exp["Experiment"] --> nd["New data"]
    nd --> obj
```

| Etapa do loop | Status neste MVP |
|---|---|
| SCIENTIFIC OBJECTIVE | **Fixo no código** ("encontrar o pico"), não interpretado de linguagem natural por um Scientific Agent — isso é V2 |
| OBSERVATION | **Implementado** — leitura real via `SimulatedDetector` (Ophyd-Async) dentro de um plano Bluesky real |
| ANALYSIS | **Parcial** — cada estratégia analisa o histórico de medições para decidir o próximo ponto; não há um módulo de "Analysis" separado nem raciocínio de agente |
| WORLD MODEL | **Não implementado** — não há `fθ(s_t, a_t) → ŝ_t+1` aprendido; a Bayesian Optimization usa um Gaussian Process como modelo substituto (surrogate) da própria função objetivo, o que é diferente de um World Model de estado/ação (V2) |
| DECISION | **Implementado** — `grid.py` / `random_search.py` / `bayesian_optimization.py` |
| SAFETY | **Não implementado como Safety Supervisor** — existe apenas validação de limites (`x_min`/`x_max`) dentro do próprio simulador (`PeakSimulator.measure`), não um supervisor de segurança separado com interlocks/budget (V2) |
| EXPERIMENT | **Implementado** — `point_measurement_plan`/`list_scan_plan` via `bluesky.RunEngine` real |
| NEW DATA | **Implementado** — persistência via Tiled real (embedded) ou fallback local |

### Arquitetura implementada no MVP

```mermaid
flowchart TB
    sim["PeakSimulator"] --> mot["SimulatedMotor"] --> det["SimulatedDetector"]
    det --> re["RunEngine (bluesky)"] --> strat["Estratégias de busca"]
    strat --> store["run_store.py"] --> rep["metrics/report.py"]
```

| Componente | Detalhe |
|---|---|
| PeakSimulator | gaussiana + ruído, pico escondido |
| SimulatedMotor | ophyd-async real, soft signal |
| SimulatedDetector | ophyd-async real, `trigger()` → `simulator.measure(x)` |
| RunEngine | bluesky real, executa `scan_plans.py` |
| Estratégias | `grid.py` / `random_search.py` / `bayesian_optimization.py`; cada estratégia chama `simulator.measure(x)` diretamente, respeitando um orçamento fixo de medições |
| `run_store.py` | Tiled real (embedded) OU fallback local |
| `metrics/report.py` | gera `experiments/report.md` |

| Módulo | Função | Teste |
|---|---|---|
| `src/beamline/simulator/peak_simulator.py` | função objetivo sintética (gaussiana + ruído) | `tests/test_simulator.py` |
| `src/beamline/devices/simulated_devices.py` | `SimulatedMotor`/`SimulatedDetector` (ophyd-async real) | `tests/test_bluesky_plan.py` |
| `src/beamline/bluesky_plans/scan_plans.py` | planos reais (`bluesky.RunEngine` real) | `tests/test_bluesky_plan.py` |
| `src/decision/grid.py` | grid scan determinístico | `tests/test_decision_strategies.py` |
| `src/decision/random_search.py` | busca aleatória com seed fixa | `tests/test_decision_strategies.py` |
| `src/decision/bayesian_optimization.py` | GP (scikit-learn) + Expected Improvement | `tests/test_decision_strategies.py` |
| `src/decision/strategy_result.py` | tipo de resultado comum às 3 estratégias | `tests/test_decision_strategies.py` |
| `src/persistence/run_store.py` | Tiled real (embedded) + fallback local | `tests/test_comparison.py` |
| `src/metrics/report.py` | relatório markdown com números medidos | `tests/test_comparison.py` |
| `experiments/run_comparison.py` | script de comparação ponta a ponta | `tests/test_comparison.py` |

---

## ⚙️ Funcionamento

Passo a passo do caso científico mínimo da spec (seção 3): localizar um pico escondido perto de `x=68` numa
função 1D ruidosa, usando um orçamento fixo de medições.

1. `PeakSimulator` representa `I(x) = baseline + amplitude · exp(-(x-peak)²/(2·width²)) + ruído`, com os
   parâmetros default `peak_position=68.0`, `peak_amplitude=0.82`, `peak_width=6.0`, `baseline=0.08`,
   `noise_std=0.01`. Os valores abaixo são o valor **verdadeiro** (`true_intensity`, sem ruído), calculados
   diretamente desses parâmetros — reproduzíveis chamando `PeakSimulator().true_intensity(x)`:

   | x | I(x) real (sem ruído) |
   |---|---|
   | 10 | 0.080 |
   | 30 | 0.080 |
   | 50 | 0.089 |
   | 60 | 0.417 |
   | 65 | 0.804 |
   | **68 (pico)** | **0.900** |
   | 70 | 0.856 |
   | 72 | 0.737 |
   | 90 | 0.081 |

   Longe do pico (`x=10`, `x=30`, `x=90`) a intensidade fica rente ao baseline (~0.08); dentro de uma janela
   estreita ao redor de `x=68` ela sobe rapidamente até o máximo de `0.90`. Um refinamento em grid denso no
   intervalo `[65, 72]` já mostra claramente esse máximo em `x=68` — é exatamente esse comportamento que
   `tests/test_dense_grid_recovers_peak_within_noise_tolerance` verifica, inclusive com ruído real aplicado
   (`noise_std=0.01`), exigindo que o pico seja recuperado dentro de uma tolerância de `±2.0`.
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

```text
objetivo fixo "achar o pico"
   │
   ▼
estrategia escolhe x ──▶ SimulatedMotor.set(x) ──▶ SimulatedDetector.trigger()+read()
   ▲                                                        │
   │                                                        ▼
   └──────── decide proximo x ◀── registra medicao (x, I(x)+ruido)
                   │
                   ▼ (quando orcamento esgota)
         best_x / best_y / objective_error / convergence_time_s
                   │
                   ▼
            run_store.py (Tiled real ou fallback) + report.md
```

---

## 🧠 Verificação / Modelagem

| Camada | O que prova | Resultado |
|---|---|---|
| `PeakSimulator` | função objetivo determinística e testável, forma coerente com a seção 3 do spec | 6 testes (`test_simulator.py`); pico recuperado dentro de `±0.1` no valor verdadeiro e `±2.0` com ruído real via grid denso |
| Integração Bluesky + Ophyd-Async | `RunEngine` real emite documentos `start/descriptor/event/stop` de verdade; valores lidos coincidem com o motor efetivamente movido; limites de movimento são respeitados (`DENIED` fora de faixa) | 4 testes (`test_bluesky_plan.py`) |
| Estratégias de decisão | Gaussian Process real (`scikit-learn`) + Expected Improvement real (`scipy.stats.norm`), sem stub de nenhum dos dois | 7 testes (`test_decision_strategies.py`), incluindo verificação **estatística em média sobre múltiplas seeds** de que BO é pelo menos tão sample-efficient quanto random — não um único resultado sortudo |
| Persistência | Tiled real (embedded) grava e **relê** dados entre processos diferentes; fallback local ativa automaticamente se o Tiled falhar, com `backend_name` deixando explícito qual backend rodou | 5 testes (`test_comparison.py`) |

**Oráculo/baseline independente:** um grid denso de 101 pontos equiespaçados (`test_dense_grid_recovers_peak_within_noise_tolerance`)
funciona como baseline determinístico, não dependente de nenhuma heurística de decisão — serve de verificação
cruzada independente de que o próprio simulador é "aprendível" dentro de uma tolerância razoável, antes de
confiar em qualquer resultado das 3 estratégias comparadas.

---

## 🧪 Desenvolvimento Experimental

Fluxo seguido nesta sessão: ler o spec completo → testar viabilidade de instalação real das libs num venv de
staging fora do Google Drive (`C:\tmp\asel-venv-build`) → implementar simulador → implementar devices/plano
reais → implementar as 3 estratégias → implementar persistência → escrever os 22 testes → rodar a suite
completa → rodar a comparação real → documentar.

### Achados reais (não plantados)

**Achado 1 — reparenting silencioso no Ophyd-Async.**
Hipótese inicial: guardar o motor como atributo simples do detector (`self._motor = motor`) seria inofensivo.
O que se testou: `bluesky.plan_stubs.trigger_and_read([detector, motor])` passou a não ler mais a posição do
motor (`motor-position` desaparecia dos eventos emitidos). Causa real: `Device.__setattr__` do `ophyd-async`
reatribui automaticamente o `.parent` de qualquer atributo que seja um `Device` — ao ser guardado como
atributo do detector, o motor virava filho do detector, e `trigger_and_read` passou a tratá-lo como
redundante (via `separate_devices`/`ancestry`), ignorando-o. Correção: usar `object.__setattr__` para guardar
a referência ao motor sem disparar o reparenting automático (ver
`src/beamline/devices/simulated_devices.py`).

**Achado 2 — `UnicodeDecodeError` do Tiled no path acentuado real do projeto.**
Hipótese inicial: `tiled.catalog.from_uri(..., init_if_not_exists=True)` funcionaria em qualquer path local.
O que se testou: a inicialização real do catálogo sobe um subprocesso (`python -m tiled catalog init ...`)
que falhava com `UnicodeDecodeError` especificamente no path real deste projeto, que contém "Automação" (com
cedilha) no Windows. Causa real: o subprocesso do Tiled não assumia UTF-8 por padrão nesse ambiente. Correção:
forçar `PYTHONUTF8=1`/`PYTHONIOENCODING=utf-8` nas variáveis de ambiente antes de chamar `from_uri` (ver
`src/persistence/run_store.py`). Confirmado que, sem a correção, o sistema cai (corretamente, com log) para o
fallback local; com a correção, o Tiled real passa a funcionar também no path acentuado real do projeto.

## 🛠️ Tecnologias

- **Linguagem:** Python 3.10
- **Experimentação científica:** Bluesky, Ophyd-Async
- **Persistência/dados:** Tiled (modo embedded), SQLite
- **Decisão/otimização:** scikit-learn (`GaussianProcessRegressor`), SciPy (`norm` para Expected Improvement), NumPy
- **Testes:** pytest

---

## 📊 Resultados (medidos nesta sessão)

Execução real de `experiments/run_comparison.py --budget 30 --seed 0` contra o simulador configurado com
pico em `x=68.0`, amplitude `0.82`, largura `6.0`, baseline `0.08`, ruído gaussiano `std=0.01`:

| Estratégia | n_measurements | best_x | best_y | objective_error | convergence_time_s |
|---|---|---|---|---|---|
| grid | 30 | 68.966 | 0.8882 | 0.966 | 0.0003 |
| random_search | 30 | 68.554 | 0.8919 | 0.554 | 0.0004 |
| bayesian_optimization | 30 | 68.334 | 0.9124 | 0.334 | 1.5005 |

`objective_error = |best_x - peak_position real|`. `convergence_time_s` mede apenas o tempo de parede gasto
pela lógica de decisão (não inclui I/O de persistência). Com este orçamento e esta seed, BO encontrou o ponto
com maior intensidade medida (`best_y`) e o menor erro em relação ao pico real, ao custo de um tempo de
decisão ~5000x maior que grid/random (ajuste do Gaussian Process a cada iteração). Limite importante: este é
um único resultado para uma seed fixa — para não tirar conclusão de um "resultado sortudo", os testes
`tests/test_decision_strategies.py::test_bayesian_optimization_is_at_least_as_sample_efficient_as_random_on_average`
e `tests/test_comparison.py::test_bayesian_optimization_objective_error_not_worse_than_grid_on_average`
verificam esse comportamento em **média sobre várias seeds**.

Estes números são reproduzíveis rodando o comando acima; não são valores fixos documentados a priori — variam
com a seed e com o orçamento.

## 🖼️ Evidências

Esta revisão não gera nenhum gráfico, screenshot ou dashboard — é um ponto explícito de honestidade, não uma
omissão: nenhuma camada de visualização foi construída no MVP. A evidência disponível é textual, gerada por
execução real:

- `experiments/report.md` (gerado em runtime, não versionado) — conteúdo real da última execução:
  ```text
  | Estrategia | n_measurements | best_x | best_y | objective_error | convergence_time_s |
  |---|---|---|---|---|---|
  | grid | 30 | 68.966 | 0.8882 | 0.966 | 0.0003 |
  | random_search | 30 | 68.554 | 0.8919 | 0.554 | 0.0004 |
  | bayesian_optimization | 30 | 68.334 | 0.9124 | 0.334 | 1.5005 |
  ```
- Saída de `pytest tests/ -q`: 22 passed (último run desta sessão, ~100s de execução).
- `runs/` (gerado em runtime, não versionado): catálogo Tiled real (`runs/.tiled/catalog.db` + dados em
  formato zarr) quando o backend Tiled está disponível, ou diretórios `runs/experiment_<estrategia>_<id>/`
  com `metadata.json`/`measurements.json`/`decisions.jsonl` no fallback local — ambos os formatos existem em
  disco nesta sessão, confirmando que os dois caminhos de código (real e fallback) foram de fato exercitados.

## 🚀 Aplicações

- Peça de portfólio demonstrando um laço completo de decisão autônoma "observar → decidir → medir" com
  bibliotecas reais do ecossistema de experimentação científica (Bluesky/Ophyd-Async/Tiled), não apenas
  teoria de Bayesian Optimization isolada.
- Harness de benchmark para comparar novas estratégias de decisão (além de grid/random/BO) contra um alvo
  sintético reproduzível, com orçamento de medições controlado.
- Base didática para introduzir os três componentes (device, plano, estratégia de decisão, persistência)
  separadamente antes de evoluir para um instrumento real ou para a arquitetura mais ambiciosa do spec
  (Scientific Agent, Safety Supervisor, World Model).

## 🔭 Visão de Longo Prazo

```mermaid
flowchart TB
    mvp["MVP (esta sessão)"] --> v2["V2 (planejado, não implementado)"] --> v3["V3 (planejado, não implementado)"]
```

| Etapa | Escopo |
|---|---|
| MVP | simulador 1D + grid/random/BO + device/plano reais + persistência real/fallback |
| V2 | Scientific Agent (interpreta objetivo) + MCP Tool Layer + Safety Supervisor + verificação cruzada (Wolfram/SymPy) + World Model + MPC sobre o World Model |
| V3 | Model-Based RL sobre o World Model do V2 + mapeamento 2D + energy scan sintético + sensores ruidosos mais realistas + streaming online + FAIR metadata rico + dashboard de observabilidade |

---

## 🗺️ Roadmap

Ver [`ROADMAP.md`](ROADMAP.md) para a separação completa MVP / V2 / V3, copiada da estrutura do spec original.

- **MVP (esta sessão)** ✅ Concluído — simulador 1D, grid/random/BO, device Ophyd-Async real, plano Bluesky
  real, persistência Tiled real (com fallback), relatório de métricas. Evidência: 22 testes passando.
- **V2** ⏳ Planejado — Scientific Agent, MCP Tool Layer, Safety Supervisor, Wolfram, World Model, MPC.
  Evidência: nenhuma — nada deste bloco tem código neste repositório.
- **V3** ⏳ Planejado — Model-Based RL, mapeamento 2D, energy scan, sensores ruidosos, streaming online,
  FAIR metadata mais rico, dashboard. Evidência: nenhuma — depende de V2.

## 🕓 Histórico e Mudanças

Ver [`CHANGELOG.md`](CHANGELOG.md) e [`WORKLOG.md`](WORKLOG.md) (log append-only desta sessão de criação).

| Versão | Data | O que mudou |
|---|---|---|
| v0.1.0 | 2026-10-08 | MVP inicial: simulador, decision strategies, Bluesky/Ophyd-Async reais, Tiled real/fallback, 22 testes |

## 🔮 Próximos Passos

**Concluídos nesta versão (v0.1.0):**
- ✅ Simulador 1D, device/plano reais, 3 estratégias de decisão, persistência real/fallback, 22 testes.

**Dependem de terceiros:**
- Nenhum pendente nesta revisão — este MVP é autocontido (sem credenciais externas, sem serviço de terceiro
  necessário; Tiled roda embedded no mesmo processo).

**Próximos técnicos (o que seria feito numa v2, sem depender de ninguém):**
- Avaliar a performance do `GaussianProcessRegressor` com orçamentos maiores (budget > ~100) — provavelmente
  precisa de uma variante esparsa (sparse GP) antes de escalar para 2D (V3), já que o custo de ajuste do GP
  cresce com o número de pontos observados.
- Iniciar V2 (Scientific Agent, MCP, Safety Supervisor, Wolfram, World Model, MPC) a partir do spec original,
  mantendo a mesma disciplina de "não alegar implementado sem teste real" usada no MVP.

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

| Ambiente | Observação |
|---|---|
| Windows | Se o path do projeto contiver caracteres acentuados (como o path real usado nesta sessão, com "Automação"), a inicialização real do Tiled pode falhar com `UnicodeDecodeError` a menos que `PYTHONUTF8=1`/`PYTHONIOENCODING=utf-8` estejam definidos — `src/persistence/run_store.py` já força isso internamente antes de chamar o Tiled; não é necessário configurar nada manualmente, mas é bom saber por quê, caso o fallback local seja ativado sem essa correção. |
| Linux/Mac | Nenhuma particularidade conhecida; a suite completa rodou nesta sessão em ~100s via Windows/PowerShell, não revalidada em Linux/Mac nesta revisão. |
| Docker / CI | Não configurado nesta revisão (não há `Dockerfile` nem workflow de CI neste repositório). |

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
├── tests/                                    # 22 testes reais
├── docs/                                     # vazio nesta revisao (reservado)
└── runs/                                     # GERADO em runtime (gitignored):
                                               #   catalogo Tiled + dados, ou
                                               #   fallback runs/experiment_NNNNN/
```

O que não é versionado e por quê: `runs/` e `experiments/report.md` são saída de execução (dados/catálogo
Tiled, relatório) — recriados a cada rodada, não fazem sentido no controle de versão (ver `.gitignore`).
`__pycache__/`, `.pytest_cache/`, `*.egg-info/`, `build/`, `dist/` e `.venv/`/`venv/` seguem o padrão usual de
projetos Python.

## 📚 Documentação

| Documento | Conteúdo |
|---|---|
| [`README.md`](README.md) | Este documento — visão geral, arquitetura, resultados, como rodar |
| [`CHANGELOG.md`](CHANGELOG.md) | Histórico de versões no formato Keep a Changelog + SemVer |
| [`ROADMAP.md`](ROADMAP.md) | Separação MVP / V2 / V3, copiada da estrutura do spec original |
| [`WORKLOG.md`](WORKLOG.md) | Log append-only da sessão de criação (o que foi feito, na ordem em que foi feito, achados incluídos) |
| [`LICENSE`](LICENSE) | Texto completo da licença MIT |

## ⚠️ Limitações

- **O backend "soft" do Ophyd-Async não é EPICS/Tango real.** Não há protocolo de controle de instrumento
  nenhum por trás — é o backend de simulação em memória da própria biblioteca `ophyd-async`, documentado como
  tal nos testes e no código.
- **O Tiled roda em modo embedded, não é o servidor completo.** O catálogo SQLite e o app Tiled rodam dentro
  do mesmo processo Python (via `Context.from_app`), sem subir `tiled serve` como processo separado — adequado
  ao escopo de um script/CLI de portfólio, não a um ambiente de produção multiusuário com múltiplos clientes
  concorrentes.
- **Não há nenhum Scientific Agent nem LLM neste repositório.** Toda a "decisão" é puramente a camada de
  execução/otimização numérica (grid determinístico, random com seed, GP + Expected Improvement) — não há
  nenhum componente de raciocínio de linguagem natural, nenhuma chamada a LLM, em lugar nenhum deste MVP.
- Scientific Agent, MCP Tool Layer, Safety Supervisor, verificação cruzada via Wolfram/SymPy, World Model,
  MPC, Model-Based RL e mapeamento 2D/energy scan **não estão implementados** nesta sessão — ver
  `ROADMAP.md`.
- Não há CI configurado, não há visualização/dashboard gerado, e a suite de testes não foi revalidada em
  Linux/Mac nesta revisão (apenas Windows/PowerShell, ver seção "Como rodar localmente").
- Os números da seção "Resultados" são de uma execução com orçamento e seed fixos (`--budget 30 --seed 0`);
  variam com outros valores — os testes cobrem essa variação em média sobre múltiplas seeds, não a página do
  README (que mostra uma execução pontual, reproduzível, não uma média estatística).

## Status

🟡 MVP técnico funcional. Núcleo (simulador, devices, planos, estratégias, persistência, relatório) validado
por 22 testes reais, sem mock do comportamento central. V2/V3 permanecem planejados/arquitetados, não
implementados.

## Contexto / Observações

Peça de portfólio pessoal (AI for Science / Autonomous Experimentation), não afiliada a nenhuma instalação
real de síncrotron/beamline. Nenhum número de "produção", "clientes" ou "escala" é alegado — todas as
métricas desta página vêm de execuções reais desta sessão (`experiments/run_comparison.py`, `pytest`), não
de estimativa de ferramenta nem de projeção.

## 🔗 Projetos Relacionados

| Projeto | Relação |
|---|---|
| `Agentic-Compute-Fabric` (Jarvis) | Orquestra "quem executa onde" (scheduling de máquinas/GPU) — não incorporado por este projeto |
| `RealTime-ML-Inference-Lab` | Serve inferência de modelos em escala quando necessário — não incorporado por este projeto |

Ver `00_MAPA_DOS_3_PROJETOS.md` (fora deste repo) para o mapa completo do ecossistema.

## 🤖 Autor

**Yuri Fernando Dubbern**

Engenharia Elétrica · Ciência da Computação · Inteligência Artificial ·
Sistemas Embarcados · Projeto de Hardware · Pesquisa e Desenvolvimento

[LinkedIn](https://www.linkedin.com/in/yuridubbern) · [GitHub](https://github.com/Yuri-Fernando) · [Lattes](http://lattes.cnpq.br/7151392692642166) · [Linktree](https://linktr.ee/yuri.f.dubbern)

## Licença

MIT — ver [LICENSE](LICENSE).
