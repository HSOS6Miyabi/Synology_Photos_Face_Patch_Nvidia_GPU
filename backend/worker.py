#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Local Unix-socket inference service."""
import argparse
from collections import OrderedDict
import hashlib
import json
import tempfile
import logging
import os
from pathlib import Path
import socket
import struct
import threading
import numpy as np
import onnxruntime as ort
from ir_onnx import convert

MAX_FRAME = 256 * 1024 * 1024
MAX_TENSORS = 64
CACHE_LIMIT = 12


def read_exact(conn, size):
    data = bytearray(size)
    view = memoryview(data)
    while view:
        count = conn.recv_into(view)
        if not count:
            raise EOFError("peer disconnected")
        view = view[count:]
    return bytes(data)


def recv(conn):
    size, = struct.unpack("<I", read_exact(conn, 4))
    if size > MAX_FRAME:
        raise ValueError("frame exceeds limit")
    return read_exact(conn, size)


def send(conn, data):
    if len(data) > MAX_FRAME:
        raise ValueError("frame exceeds limit")
    conn.sendall(struct.pack("<I", len(data)))
    conn.sendall(data)


def names(conn):
    count, = struct.unpack("<I", recv(conn))
    if not 0 < count <= MAX_TENSORS:
        raise ValueError("invalid tensor count")
    result = [recv(conn).decode("utf8") for _ in range(count)]
    if len(set(result)) != count or any(len(x) > 4096 for x in result):
        raise ValueError("invalid tensor names")
    return result


class Backend:
    def __init__(self, cpu=False, device=0):
        self.cpu, self.device = cpu, device
        self.provider = "CPUExecutionProvider" if cpu else "CUDAExecutionProvider"
        if self.provider not in ort.get_available_providers():
            raise RuntimeError("required execution provider unavailable: " + self.provider)
        self.cache = OrderedDict()
        self.lock = threading.Lock()

    def compile(self, xml, weights):
        key = hashlib.sha256(struct.pack('<I', len(xml)) + xml + weights).digest()
        with self.lock:
            if key in self.cache:
                self.cache.move_to_end(key)
                return self.cache[key]
            model, inputs, outputs = convert(xml, weights)
            opts = ort.SessionOptions()
            opts.log_severity_level = 3
            opts.intra_op_num_threads = 2
            opts.inter_op_num_threads = 1
            if not self.cpu:
                opts.enable_profiling = True
                opts.profile_file_prefix = str(Path(tempfile.gettempdir()) / ("spcuda-" + key.hex()[:16]))
            providers = [self.provider] if self.cpu else [
                (self.provider, {"device_id": self.device, "cudnn_conv_algo_search": "HEURISTIC", "use_tf32": 0}),
                "CPUExecutionProvider"]
            session = ort.InferenceSession(model.SerializeToString(), sess_options=opts, providers=providers)
            session.disable_fallback()
            if self.provider not in session.get_providers():
                raise RuntimeError("required execution provider failed to initialize")
            if not self.cpu:
                # Confirm a compute-intensive operation actually executes on the CUDA provider.
                feeds = {i.name: np.zeros(i.shape, dtype=np.float32) for i in session.get_inputs()}
                try:
                    session.run(None, feeds)
                finally:
                    profile = Path(session.end_profiling())
                try:
                    events = json.loads(profile.read_text())
                    compute = [e["args"] for e in events if e.get("cat") == "Node"
                               and e.get("name", "").endswith("_kernel_time")
                               and e.get("args", {}).get("op_name") in
                               ("Conv", "FusedConv", "NhwcConv", "Gemm", "FusedGemm", "MatMul", "FusedMatMul")]
                    if not compute or not all(e.get("provider") == self.provider for e in compute):
                        raise RuntimeError("neural network compute operators were not assigned to CUDA")
                finally:
                    profile.unlink(missing_ok=True)
            value = session, inputs, outputs
            self.cache[key] = value
            while len(self.cache) > CACHE_LIMIT:
                self.cache.popitem(last=False)
            logging.info("Loaded %s with %s", model.graph.name, self.provider)
            return value

    def connection(self, conn):
        with conn:
            conn.settimeout(180)
            try:
                if recv(conn) != b"SPCUDA1":
                    raise ValueError("unsupported protocol")
                xml, weights = recv(conn), recv(conn)
                input_names, output_names = names(conn), names(conn)
                session, input_alias, output_alias = self.compile(xml, weights)
                input_map = {x: input_alias[x] for x in input_names}
                output_map = [output_alias[x] for x in output_names]
                metadata = {i.name: i for i in session.get_inputs()}
                if set(input_map.values()) != set(metadata):
                    raise ValueError("input tensors do not match IR")
                if len(set(output_map)) != len(output_map) or set(output_map) != {i.name for i in session.get_outputs()}:
                    raise ValueError("output tensors do not match IR")
                for item in metadata.values():
                    if item.type != "tensor(float)" or any(not isinstance(x, int) or x <= 0 for x in item.shape):
                        raise ValueError("only static FP32 input tensors are supported")
                send(conn, b"")
                send(conn, b"CPU" if self.cpu else b"CUDA")
            except EOFError:
                return
            except Exception as exc:
                logging.exception("Model load failed")
                send(conn, str(exc).encode()[:4096])
                return
            while True:
                try:
                    conn.settimeout(None)
                    if recv(conn) != b"I":
                        raise ValueError("invalid inference request")
                    conn.settimeout(180)
                    feeds = {}
                    for name, onnx_name in input_map.items():
                        raw = recv(conn)
                        expected = metadata[onnx_name].shape
                        data = np.frombuffer(raw, dtype="<f4")
                        if data.size != np.prod(expected):
                            raise ValueError("input byte size mismatch: " + name)
                        feeds[onnx_name] = data.reshape(expected)
                    result = session.run(output_map, feeds)
                    encoded = []
                    for value in result:
                        if value.dtype != np.float32 or not np.isfinite(value).all():
                            raise ValueError("invalid inference output")
                        encoded.append(np.ascontiguousarray(value, dtype="<f4").tobytes())
                    send(conn, b"")
                    for raw in encoded:
                        send(conn, raw)
                except EOFError:
                    return
                except Exception as exc:
                    logging.exception("Inference failed")
                    send(conn, str(exc).encode()[:4096])
                    return


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--socket", type=Path, default=Path("/var/run/synophoto-cuda/worker.sock"))
    ap.add_argument("--gid", type=int, default=os.getgid())
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--cpu-test", action="store_true")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    backend = Backend(args.cpu_test, args.device)
    limit = threading.BoundedSemaphore(32)
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as server:
        if args.socket.exists():
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as check:
                try:
                    check.connect(str(args.socket))
                except ConnectionRefusedError:
                    args.socket.unlink()
                else:
                    raise RuntimeError("worker already running")
        server.bind(str(args.socket))
        os.chown(args.socket, -1, args.gid)
        args.socket.chmod(0o660)
        server.listen(32)
        logging.info("Listening at %s using %s", args.socket, backend.provider)
        while True:
            conn, _ = server.accept()
            if not limit.acquire(blocking=False):
                conn.close()
                continue

            def handle(sock):
                try:
                    backend.connection(sock)
                except (OSError, EOFError):
                    logging.debug("Client disconnected")
                finally:
                    limit.release()

            threading.Thread(target=handle, args=(conn,), daemon=True).start()


if __name__ == "__main__":
    main()
