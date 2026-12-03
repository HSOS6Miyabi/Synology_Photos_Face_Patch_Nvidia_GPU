# SPDX-License-Identifier: GPL-3.0-only
"""Test the worker's wire format, cache eviction and invalid client requests."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import os
import socket
import struct
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
from worker import check_cuda_device, recv, send, tensor_bytes, validate_tensor_budget, validate_profile
from unittest.mock import patch


def graph(factor):
    xml = b"""<net name="test" version="10"><layers>
      <layer id="0" name="input" type="Parameter" version="opset1">
        <data element_type="f32" shape="2,2"/>
        <output><port id="0" names="input" precision="FP32"><dim>2</dim><dim>2</dim></port></output>
      </layer>
      <layer id="1" name="weight" type="Const" version="opset1">
        <data element_type="f32" shape="2,2" offset="0" size="16"/>
        <output><port id="0" precision="FP32"><dim>2</dim><dim>2</dim></port></output>
      </layer>
      <layer id="2" name="result" type="MatMul" version="opset1">
        <data transpose_a="false" transpose_b="false"/>
        <input><port id="0"><dim>2</dim><dim>2</dim></port><port id="1"><dim>2</dim><dim>2</dim></port></input>
        <output><port id="2" precision="FP32"><dim>2</dim><dim>2</dim></port></output>
      </layer>
      <layer id="3" name="sink" type="Result" version="opset1">
        <input><port id="0" precision="FP32"><dim>2</dim><dim>2</dim></port></input>
      </layer>
    </layers><edges>
      <edge from-layer="0" from-port="0" to-layer="2" to-port="0"/>
      <edge from-layer="1" from-port="0" to-layer="2" to-port="1"/>
      <edge from-layer="2" from-port="2" to-layer="3" to-port="0"/>
    </edges></net>"""
    weights = (np.eye(2, dtype="<f4") * factor).astype("<f4").tobytes()
    key = hashlib.sha256(struct.pack("<I", len(xml)) + xml + weights).digest()
    return xml, weights, key


def status(conn, ok=True):
    result = recv(conn, limit=4096)
    assert bool(result) != ok, bytes(result).decode(errors="replace")


def socket_client():
    conn = socket.socket(socket.AF_UNIX)
    conn.settimeout(20)
    conn.connect(os.environ["SPCUDA_SOCKET"])
    return conn


def desc(conn, name, shape):
    send(conn, struct.pack("<I", 1))
    send(conn, name)
    send(conn, struct.pack("<" + "Q" * len(shape), *shape))


def infer(factor, expected=None, bad_shape=False):
    xml, weights, key = graph(factor)
    with socket_client() as conn:
        send(conn, b"SPCUDA2")
        send(conn, key)
        decision = bytes(recv(conn, exact=1))
        assert decision in (b"H", b"M")
        if expected is not None:
            assert decision == expected, (factor, decision, expected)
        if decision == b"M":
            send(conn, xml)
            send(conn, weights)
        status(conn)
        assert recv(conn, exact=32) == key
        assert recv(conn, limit=8) == b"CPU"
        desc(conn, b"input", [1, 4] if bad_shape else [2, 2])
        desc(conn, b"result", [2, 2])
        status(conn, not bad_shape)
        if bad_shape:
            return
        send(conn, b"I")
        values = np.array([[1, 2], [3, 4]], dtype="<f4")
        send(conn, values.tobytes())
        status(conn)
        actual = np.frombuffer(recv(conn, exact=16), dtype="<f4").reshape(2, 2)
        np.testing.assert_array_equal(actual, values * factor)


def main():
    with socket_client() as conn:
        send(conn, b"SPCUDA_HEALTH")
        assert recv(conn, limit=8) == b"CPU"
        assert recv(conn, limit=64) == b""
    infer(1, b"M")
    infer(1, b"H")
    infer(1, b"H", bad_shape=True)
    for i in range(2, 9):
        infer(i, b"M")
    infer(1, b"M")  # six-entry cache evicted the first graph
    with ThreadPoolExecutor(max_workers=12) as pool:
        list(pool.map(infer, [1] * 36))
        list(pool.map(infer, list(range(10, 46))))
    with socket_client() as conn:
        conn.sendall(struct.pack("<I", 0xffffffff))
        status(conn, False)
    with socket_client() as conn:
        xml, weights, _ = graph(1)
        send(conn, b"SPCUDA2")
        send(conn, b"\x01" * 32)
        assert recv(conn, exact=1) == b"M"
        send(conn, xml)
        send(conn, weights)
        status(conn, False)
    infer(1)
    assert tensor_bytes([2, 2]) == 16
    assert validate_tensor_budget([[2, 2], [2, 2]]) == 32
    try:
        validate_tensor_budget([[64 * 1024 * 1024], [1]])
    except ValueError:
        pass
    else:
        raise AssertionError("aggregate tensor budget exceeded")
    # Reject a descriptor table with individually valid but cumulatively
    # oversized tensors before reading any tensor payload.
    with socket_client() as conn:
        xml, weights, key = graph(1)
        send(conn, b"SPCUDA2")
        send(conn, key)
        if recv(conn, exact=1) == b"M":
            send(conn, xml)
            send(conn, weights)
        status(conn)
        recv(conn, exact=32)
        recv(conn, limit=8)
        send(conn, struct.pack("<I", 2))
        for name, size in ((b"input", 64*1024*1024), (b"extra", 1)):
            send(conn, name)
            send(conn, struct.pack("<Q", size))
        status(conn, False)
    try:
        tensor_bytes([2**63])
    except ValueError:
        pass
    else:
        raise AssertionError("oversized tensor accepted")
    event = {"cat": "Node", "name": "test_kernel_time",
             "args": {"op_name": "Conv", "provider": "CUDAExecutionProvider"}}
    validate_profile([event], "CUDAExecutionProvider")
    try:
        validate_profile([event], "CPUExecutionProvider")
    except RuntimeError:
        pass
    else:
        raise AssertionError("incorrect execution provider accepted")
    with patch("worker.ctypes.CDLL", side_effect=OSError("driver missing")):
        try:
            check_cuda_device(0)
        except RuntimeError as exc:
            assert "driver library is unavailable" in str(exc)
        else:
            raise AssertionError("missing CUDA driver accepted")
    print("PASS wire protocol, cache hit/eviction, concurrent clients, malformed frames and driver validation")


if __name__ == "__main__":
    main()
