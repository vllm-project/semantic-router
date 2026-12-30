"""Placement and connection checks on hosts without torch_npu."""

from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import Mock
from uuid import UUID

import pytest
from vllm_srun.distributed import npu
from vllm_srun.distributed.topology import Replica
from vllm_srun.errors import UnsupportedArgumentError, UnsupportedDeviceError
from vllm_srun.execution import worker
from vllm_srun.execution.bootstrap import StagedLoad
from vllm_srun.execution.coordinator import Coordinator
from vllm_srun.execution.protocol import Frame, Phase


@pytest.mark.parametrize("devices", [(), (1, 1), (False, 1), (0, -1), [1, 2]])
def test_invalid_placement(devices):
    with pytest.raises(ValueError, match="ordinals"):
        npu.NPUDevices(devices)


def test_visible_ordinals_do_not_identify_the_hardware(monkeypatch):
    api = Mock()
    api.device_count.return_value = 4
    api.current_device.return_value = 3
    props = SimpleNamespace(uuid=UUID(int=8))
    api.get_device_properties.return_value = props
    monkeypatch.setattr(npu, "_runtime", lambda: api)
    monkeypatch.setattr(npu.dist, "is_backend_available", lambda name: name == "hccl")
    placement = npu.NPUDevices((3, 1))
    replica = Replica(2, 2, 0)
    assert placement.discover(replica, 0) == (3, *props.uuid.bytes)
    api.set_device.assert_called_once_with(3)
    for invalid in (None, UUID(int=0)):
        props.uuid = invalid
        with pytest.raises(ValueError):
            placement.discover(replica, 0)
    with pytest.raises(UnsupportedDeviceError, match="index 4"):
        npu.NPUDevices((1, 4)).discover(replica, 1)
    api.device_count.return_value = 0
    with pytest.raises(RuntimeError, match="available yet"):
        placement.discover(replica, 0)
    api.device_count.return_value = 4
    with pytest.raises(RuntimeError, match="binding"):
        placement.discover(replica, 1)
    with pytest.raises(RuntimeError, match="changed"), placement.open(
        replica, 1, "", 1
    ):
        pytest.fail("opened an HCCL group on the wrong device")


@pytest.mark.parametrize("error", [UnsupportedArgumentError, UnsupportedDeviceError])
def test_permanent_discovery_failure_stops_before_connect(monkeypatch, error):
    replica = Replica(3, 2, 0)
    placement = Mock(devices=(0, 1))
    placement.discover.side_effect = error("worker-only diagnostic")
    load = StagedLoad(Mock(), (), (), "float32", 1, placement)
    request = Frame(0, Phase.DISCOVER).encode(replica, 1)
    monkeypatch.setattr(worker, "recv_frame", Mock(side_effect=[request, EOFError()]))
    send = Mock()
    monkeypatch.setattr(worker, "send_frame", send)
    worker.worker_main(None, replica, 1, "", 10, load)
    placement.open.assert_not_called()
    send.assert_called_once()
    other = Frame(0, Phase.DISCOVER, (0, 1)).encode(replica, 0, reply=True)
    channel = Mock()
    channel.exchange.return_value = [other, send.call_args.args[1]]
    with pytest.raises(error, match="rank 1") as failure:
        Coordinator(replica, channel, 10).start(10, load)
    assert "worker-only" not in str(failure.value)
    channel.exchange.assert_called_once()


@pytest.mark.parametrize("fail", [False, True])
def test_connect_waits_for_device_probe(monkeypatch, fail):
    replica = Replica(3, 2, 0)
    phases = iter((Phase.DISCOVER, Phase.CONNECT))
    observed = []

    @contextmanager
    def opening(*args):
        observed.append("probe")
        if fail:
            raise RuntimeError("probe failed")
        yield object()

    def receive(sock):
        return Frame(0, next(phases)).encode(replica, 0)

    def send(sock, raw):
        observed.append(Frame.decode(raw, replica, 0, reply=True).phase)

    def inspect(*args):
        raise RuntimeError("entered inspection")

    placement = SimpleNamespace(discover=lambda *args: (0, 1), open=opening)
    load = StagedLoad(Mock(), (), (), "float32", 1, placement)
    monkeypatch.setattr(worker, "recv_frame", receive)
    monkeypatch.setattr(worker, "send_frame", send)
    monkeypatch.setattr(StagedLoad, "activate", inspect)
    with pytest.raises(
        RuntimeError, match="probe failed" if fail else "entered inspection"
    ):
        worker.worker_main(None, replica, 0, "", 10, load)
    assert observed == [Phase.DISCOVER, "probe"] + ([] if fail else [Phase.CONNECT])
