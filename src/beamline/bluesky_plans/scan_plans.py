"""Planos Bluesky REAIS (RunEngine real, `bluesky.plan_stubs`/`bluesky.plans`
de verdade -- nao e uma reimplementacao) executados contra os devices
simulados de `src/beamline/devices/simulated_devices.py`.

`point_measurement_plan` e o plano basico pedido pelo MVP (spec secao 22,
"basic Bluesky plan"): move o motor para x, dispara o detector e le o valor,
dentro de um `run` de verdade (ha `start`/`descriptor`/`event`/`stop` reais
emitidos pelo `RunEngine`).

`list_scan_plan` encadeia varias posicoes dentro de um unico run -- usado
pelas estrategias de grid/random para registrar seus pontos como um scan
Bluesky coerente (alem de usarem o `PeakSimulator` diretamente para a logica
de decisao, que precisa rodar fora do generator do plano).
"""

from __future__ import annotations

from collections.abc import Generator
from typing import Any

import bluesky.plan_stubs as bps
import bluesky.preprocessors as bpp

from src.beamline.devices.simulated_devices import SimulatedDetector, SimulatedMotor


def point_measurement_plan(
    motor: SimulatedMotor, detector: SimulatedDetector, x: float
) -> Generator[Any, Any, None]:
    """Plano Bluesky real: move o motor para x, dispara e le o detector."""

    @bpp.run_decorator(md={"plan_name": "point_measurement_plan", "x": x})
    def _plan():
        yield from bps.mv(motor, x)
        yield from bps.trigger_and_read([detector, motor])

    yield from _plan()


def list_scan_plan(
    motor: SimulatedMotor, detector: SimulatedDetector, positions: list[float]
) -> Generator[Any, Any, None]:
    """Plano Bluesky real: varre uma lista de posicoes dentro de um unico run."""

    @bpp.run_decorator(md={"plan_name": "list_scan_plan", "positions": positions})
    def _plan():
        for x in positions:
            yield from bps.mv(motor, x)
            yield from bps.trigger_and_read([detector, motor])

    yield from _plan()
