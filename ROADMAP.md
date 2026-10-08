# Roadmap

Copiado/adaptado da seção 22 do spec original (`01_Autonomous-Scientific-Experiment-Lab.md`), separando
claramente o que foi implementado nesta sessão (MVP) do que permanece planejado/arquitetado (V2, V3), em
linha com a seção 25 do spec ("Status real").

## MVP — ✅ implementado nesta sessão (v0.1.0)

- [x] synthetic 1D experiment (`PeakSimulator`, gaussiana + ruído, pico escondido parametrizável)
- [x] Grid scan determinístico (`src/decision/grid.py`)
- [x] Random search com seed fixa (`src/decision/random_search.py`)
- [x] Bayesian Optimization real — Gaussian Process (scikit-learn) + Expected Improvement
      (`src/decision/bayesian_optimization.py`)
- [x] basic Bluesky plan — `bluesky.RunEngine` real executando planos reais
      (`src/beamline/bluesky_plans/scan_plans.py`)
- [x] simulated Ophyd-Async device — `StandardReadable` real com backend "soft"
      (`src/beamline/devices/simulated_devices.py`)
- [x] Tiled persistence — Tiled real em modo embedded, com fallback local documentado
      (`src/persistence/run_store.py`)
- [x] metrics/report — `experiments/report.md` com números medidos (`src/metrics/report.py`)
- [x] 22 testes reais cobrindo todo o acima (`tests/`)

## V2 — ⏳ planejado/arquitetado, NÃO implementado

Não alegar como implementado até validação real (spec seção 25):

- [ ] Scientific Agent (planner agent, seção 7 do spec) — interpreta objetivo, decompõe hipótese, formula
      intenção estruturada
- [ ] MCP Tool Layer (seção 8) — `experiment.*`, `motor.*`, `detector.*`, `model.*`, `planner.*`, `safety.*`,
      `metadata.*`, `scientific.*`
- [ ] Safety Supervisor (seção 9) — validação de limites/interlocks/budget antes de qualquer ação física
- [ ] Wolfram provider + verificação cruzada (seção 14/15) — SymPy/SciPy como verificador independente
- [ ] World Model (seção 10) — `fθ(s_t, a_t) → ŝ_t+1`, previsão + incerteza
- [ ] MPC (seção 11) — CEM/random shooting/gradient-based sobre o World Model

## V3 — ⏳ planejado/arquitetado, NÃO implementado

- [ ] Model-Based RL (seção 13) — estado/ação/reward definidos no spec, usando o World Model do V2
- [ ] 2D mapping — `(x, y) → intensity`, reconstrução de região de interesse sem rasterizar toda a superfície
- [ ] Energy scan sintético — localizar transição/edge/anomalia num espectro simulado
- [ ] Sensores ruidosos (EXP-008 do spec) — perfis de ruído mais realistas/não-gaussianos
- [ ] Streaming online (dados live via Tiled)
- [ ] FAIR metadata mais rico (proveniência completa: `git_commit`, `model_version`, `verification`, etc. —
      spec seção 17)
- [ ] Dashboard de observabilidade (métricas da seção 18 do spec: `decision_latency`, `tool_latency`,
      `constraint_violations`, `fallback_count`, etc.)

## Fora de escopo deste projeto (pertence a outros repos do ecossistema)

- Scheduling de máquinas/GPU, seleção de harness/modelo de coding agent — pertence a `Agentic-Compute-Fabric`
  (Jarvis).
- Batching/serving de inferência de modelos (vLLM/Triton/CUDA) — pertence a `RealTime-ML-Inference-Lab`.

Ver `00_MAPA_DOS_3_PROJETOS.md` (fora deste repo) para a regra de separação completa.
