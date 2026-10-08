"""Persistencia de runs (spec secao 16 "Data Plane" e secao 17 "FAIR/Provenance").

Backend primario: **Tiled real** (`tiled.catalog.from_uri` + `tiled.server.app.build_app`
+ `tiled.client`), usado em modo *embedded* -- o catalogo SQLite e o app Tiled
rodam dentro do mesmo processo Python (via `starlette.testclient.TestClient`
por baixo do `Context.from_app`), sem precisar subir `tiled serve` como
processo separado. Isso E a lib Tiled real (nao uma reimplementacao), apenas
num modo de implantacao mais simples, adequado a um script de linha de
comando/CLI em vez de um servico de longa duracao. O catalogo (`catalog.db`,
SQLite) e o `writable_storage` (arrays em disco) sao persistentes entre
execucoes -- testado reabrindo o catalogo num processo novo e lendo os dados
de volta.

Fallback honesto: se a inicializacao do Tiled falhar nesta sessao/ambiente
(dependencia nao instalada, erro de runtime, etc.), cai para `LocalRunStore`,
que implementa a estrutura `runs/experiment_NNNNN/` da secao 17 do spec
(metadata.json, measurements.json, decisions.jsonl) em arquivos locais puros
-- **isto NAO e o Tiled real**, e so uma estrutura de diretorios equivalente,
e o campo `backend_name` do store deixa isso explicito para quem consome os
runs depois.
"""

from __future__ import annotations

import json
import os
import uuid
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Protocol

import numpy as np

from src.beamline.simulator.peak_simulator import PeakSimulatorConfig
from src.decision.strategy_result import StrategyResult

SOFTWARE_VERSION = "0.1.0"


class RunStore(Protocol):
    backend_name: str

    def save_run(
        self,
        strategy_name: str,
        result: StrategyResult,
        simulator_config: PeakSimulatorConfig,
        budget: int,
        seed: int,
    ) -> str:
        ...

    def close(self) -> None:
        ...


def _build_metadata(
    run_id: str,
    strategy_name: str,
    result: StrategyResult,
    simulator_config: PeakSimulatorConfig,
    budget: int,
    seed: int,
) -> dict:
    return {
        "experiment_id": run_id,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "objective": "find_hidden_peak_1d",
        "strategy_name": strategy_name,
        "parameters": {
            "budget": budget,
            "seed": seed,
            "simulator_config": asdict(simulator_config),
        },
        "software_version": SOFTWARE_VERSION,
        "results": {
            "number_of_measurements": result.number_of_measurements,
            "best_x": result.best_x,
            "best_y": result.best_y,
            "objective_error": result.objective_error,
            "convergence_time_seconds": result.convergence_time_seconds,
        },
    }


class TiledRunStore:
    """Backend de persistencia usando a lib Tiled real, em modo embedded."""

    def __init__(self, runs_dir: Path):
        # `from_uri(..., init_if_not_exists=True)` sobe um subprocesso
        # (`python -m tiled catalog init ...`) para inicializar o catalogo.
        # Em paths do Windows com caracteres acentuados (ex.: "Automação",
        # que e exatamente o nome da pasta deste projeto), esse subprocesso
        # pode falhar com UnicodeDecodeError se o processo filho nao estiver
        # rodando em modo UTF-8. Forcar PYTHONUTF8/PYTHONIOENCODING aqui
        # corrige isso -- testado e confirmado nesta sessao (sem isso, o
        # Tiled real falha neste path especifico e cai para o fallback local).
        os.environ.setdefault("PYTHONUTF8", "1")
        os.environ.setdefault("PYTHONIOENCODING", "utf-8")

        from tiled.catalog import from_uri
        from tiled.client import Context, from_context
        from tiled.server.app import build_app

        tiled_dir = runs_dir / ".tiled"
        data_dir = tiled_dir / "data"
        data_dir.mkdir(parents=True, exist_ok=True)
        catalog_db = tiled_dir / "catalog.db"

        catalog = from_uri(
            f"sqlite+aiosqlite:///{catalog_db.as_posix()}",
            writable_storage=str(data_dir),
            init_if_not_exists=True,
        )
        app = build_app(catalog)
        self._context_cm = Context.from_app(app)
        context = self._context_cm.__enter__()
        self._client = from_context(context)
        self.backend_name = "tiled (real lib, embedded in-process server, SQLite catalog)"

    def save_run(
        self,
        strategy_name: str,
        result: StrategyResult,
        simulator_config: PeakSimulatorConfig,
        budget: int,
        seed: int,
    ) -> str:
        run_id = f"{strategy_name}_{uuid.uuid4().hex[:8]}"
        metadata = _build_metadata(run_id, strategy_name, result, simulator_config, budget, seed)
        measurements = np.array([result.measurements_x, result.measurements_y])
        self._client.write_array(measurements, key=run_id, metadata=metadata)
        return run_id

    def close(self) -> None:
        self._context_cm.__exit__(None, None, None)


class LocalRunStore:
    """Fallback local: estrutura runs/experiment_NNNNN/ (spec secao 17), SEM Tiled real."""

    def __init__(self, runs_dir: Path):
        self.runs_dir = runs_dir
        self.runs_dir.mkdir(parents=True, exist_ok=True)
        self.backend_name = (
            "local filesystem fallback (NAO e Tiled real -- estrutura equivalente "
            "runs/experiment_NNNNN/ em JSON puro)"
        )

    def save_run(
        self,
        strategy_name: str,
        result: StrategyResult,
        simulator_config: PeakSimulatorConfig,
        budget: int,
        seed: int,
    ) -> str:
        run_id = f"{strategy_name}_{uuid.uuid4().hex[:8]}"
        run_dir = self.runs_dir / f"experiment_{run_id}"
        run_dir.mkdir(parents=True, exist_ok=True)

        metadata = _build_metadata(run_id, strategy_name, result, simulator_config, budget, seed)
        (run_dir / "metadata.json").write_text(
            json.dumps(metadata, indent=2), encoding="utf-8"
        )

        measurements = {
            "x": result.measurements_x,
            "y": result.measurements_y,
        }
        (run_dir / "measurements.json").write_text(
            json.dumps(measurements, indent=2), encoding="utf-8"
        )

        with (run_dir / "decisions.jsonl").open("w", encoding="utf-8") as fh:
            for step, (x, y) in enumerate(zip(result.measurements_x, result.measurements_y)):
                fh.write(json.dumps({"step": step, "x": x, "y": y}) + "\n")

        return run_id

    def close(self) -> None:
        pass


def get_run_store(runs_dir: Path) -> RunStore:
    """Tenta o backend Tiled real; cai para o fallback local se falhar.

    A escolha e logada via `print` (nao silenciosa) para que quem executa
    saiba exatamente qual backend persistiu os dados.
    """
    try:
        store = TiledRunStore(runs_dir)
        print(f"[persistence] backend ativo: {store.backend_name}")
        return store
    except Exception as exc:  # noqa: BLE001 - fallback deliberado e amplo
        print(
            f"[persistence] Tiled real indisponivel ({type(exc).__name__}: {exc}). "
            "Usando fallback local (NAO e Tiled real)."
        )
        store = LocalRunStore(runs_dir)
        print(f"[persistence] backend ativo: {store.backend_name}")
        return store
