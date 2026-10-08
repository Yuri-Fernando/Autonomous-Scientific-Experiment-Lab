"""Testes reais de integracao Bluesky + Ophyd-Async + simulador.

Usa o `RunEngine` REAL do bluesky executando os planos reais de
`src/beamline/bluesky_plans/scan_plans.py` contra os devices reais de
`src/beamline/devices/simulated_devices.py`. Nenhum destes componentes e
mockado -- e o comportamento central que esta sob teste.
"""

from __future__ import annotations

from bluesky import RunEngine

from src.beamline.bluesky_plans.scan_plans import list_scan_plan, point_measurement_plan
from src.beamline.devices.simulated_devices import SimulatedDetector, SimulatedMotor
from src.beamline.simulator.peak_simulator import PeakSimulator, PeakSimulatorConfig

CONFIG = PeakSimulatorConfig(peak_position=68.0, peak_amplitude=0.82, peak_width=6.0, noise_std=0.0)


def _make_devices(seed: int = 0):
    sim = PeakSimulator(config=CONFIG, seed=seed)
    motor = SimulatedMotor(name="motor")
    detector = SimulatedDetector(sim, motor, name="det")
    return sim, motor, detector


def test_point_measurement_plan_emits_full_run_documents():
    sim, motor, detector = _make_devices()
    RE = RunEngine({})
    docs = []
    RE.subscribe(lambda name, doc: docs.append((name, doc)))

    RE(point_measurement_plan(motor, detector, 68.0))

    doc_names = [name for name, _ in docs]
    assert doc_names == ["start", "descriptor", "event", "stop"]

    stop_doc = docs[-1][1]
    assert stop_doc["exit_status"] == "success"


def test_point_measurement_plan_reads_expected_intensity():
    sim, motor, detector = _make_devices()
    RE = RunEngine({})
    docs = []
    RE.subscribe(lambda name, doc: docs.append((name, doc)))

    RE(point_measurement_plan(motor, detector, 68.0))

    event = next(doc for name, doc in docs if name == "event")
    measured_intensity = event["data"]["det-intensity"]
    expected = sim.true_intensity(68.0)
    assert abs(measured_intensity - expected) < 1e-9


def test_list_scan_plan_visits_all_positions_in_order():
    sim, motor, detector = _make_devices()
    RE = RunEngine({})
    docs = []
    RE.subscribe(lambda name, doc: docs.append((name, doc)))

    positions = [10.0, 30.0, 50.0, 68.0, 90.0]
    RE(list_scan_plan(motor, detector, positions))

    events = [doc for name, doc in docs if name == "event"]
    assert len(events) == len(positions)

    measured_positions = [e["data"]["motor-position"] for e in events]
    assert measured_positions == positions

    measured_intensities = [e["data"]["det-intensity"] for e in events]
    expected_intensities = [sim.true_intensity(x) for x in positions]
    for measured, expected in zip(measured_intensities, expected_intensities):
        assert abs(measured - expected) < 1e-9


def test_motor_rejects_move_outside_limits():
    import asyncio

    sim, motor, detector = _make_devices()

    async def try_move():
        await motor.set(100000.0)

    raised = False
    try:
        asyncio.run(try_move())
    except ValueError:
        raised = True

    assert raised
