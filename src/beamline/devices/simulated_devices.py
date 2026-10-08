"""Device simulado usando a biblioteca ophyd-async REAL (nao e uma interface
compatível reimplementada -- `ophyd_async` e instalado via pip e usado de
verdade aqui: `StandardReadable`, `soft_signal_rw`, `AsyncStatus`).

Dois devices:

- `SimulatedMotor`: implementa o protocolo `Movable`/`Locatable` do bluesky
  (via `set()`), expondo um `SignalRW[float]` de posicao, construido com
  `soft_signal_rw` (backend "soft" do ophyd-async, nao ha hardware/EPICS
  real por tras -- isso e deliberado e documentado: o objetivo do MVP e
  simular o beamline, nao conectar a um IOC real).
- `SimulatedDetector`: implementa `Triggerable`/`Readable`, com um
  `SignalR[float]` de intensidade, construido com `soft_signal_r_and_setter`.
  No `trigger()`, le a posicao atual do motor ligado e chama
  `PeakSimulator.measure(x)`, escrevendo o resultado no signal.

Isso corresponde ao item do spec: "simulated Ophyd-Async device" do MVP
(secao 22) -- device real da lib, backend de simulacao (nao EPICS/Tango).
"""

from __future__ import annotations

from ophyd_async.core import (
    AsyncStatus,
    StandardReadable,
    soft_signal_r_and_setter,
    soft_signal_rw,
)

from src.beamline.simulator.peak_simulator import PeakSimulator


class SimulatedMotor(StandardReadable):
    """Motor simulado -- controla a variavel x = posicao da amostra (spec secao 3)."""

    def __init__(self, name: str = "motor", limits: tuple[float, float] = (0.0, 100.0)):
        self.limits = limits
        with self.add_children_as_readables():
            self.position = soft_signal_rw(float, initial_value=0.0, name="position")
        super().__init__(name=name)

    @AsyncStatus.wrap
    async def set(self, value: float) -> None:
        lo, hi = self.limits
        if not (lo <= value <= hi):
            raise ValueError(f"move_motor({value}) DENIED - allowed_range=[{lo}, {hi}]")
        await self.position.set(value)

    async def read_position(self) -> float:
        return await self.position.get_value()


class SimulatedDetector(StandardReadable):
    """Detector simulado -- mede I(x) via `PeakSimulator`, ligado a um `SimulatedMotor`."""

    def __init__(
        self,
        simulator: PeakSimulator,
        motor: SimulatedMotor,
        name: str = "detector",
    ):
        self._simulator = simulator
        self._motor = motor
        self.intensity, self._set_intensity = soft_signal_r_and_setter(
            float, initial_value=0.0, name="intensity"
        )
        with self.add_children_as_readables():
            pass
        super().__init__(name=name)
        # expõe o signal de leitura como child readable
        self.add_readables([self.intensity])

    @AsyncStatus.wrap
    async def trigger(self) -> None:
        x = await self._motor.position.get_value()
        value = self._simulator.measure(x)
        self._set_intensity(value)
