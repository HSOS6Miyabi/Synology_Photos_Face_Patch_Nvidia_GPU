#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Local, bounded Unix-socket inference service."""
import argparse
import ctypes
from collections import OrderedDict
import fcntl
import hashlib
import json
import logging
import math
import os
from pathlib import Path
import socket
import signal
import stat
import struct
import tempfile
import threading
import time

import numpy as np
import onnx
from onnx import helper as H, TensorProto
import onnxruntime as ort
from ir_onnx import convert

DEFAULT_SOCKET = Path("/var/lib/synophoto-cuda/run/worker.sock")
MAX_FRAME = 256 * 1024 * 1024
MAX_XML = 8 * 1024 * 1024
MAX_REQUEST_BYTES = 256 * 1024 * 1024
MAX_TENSORS = 64
COMPUTE_OPS = {"Conv", "FusedConv", "NhwcConv", "Gemm", "FusedGemm",
               "MatMul", "FusedMatMul", "ConvTranspose"}


def read_exact(conn, size):
    data = bytearray(size)
    view = memoryview(data)
    while view:
        count = conn.recv_into(view)
        if not count:
            raise EOFError("peer disconnected")
        view = view[count:]
    return data


def recv(conn, limit=MAX_FRAME, exact=None):
    size, = struct.unpack("<I", read_exact(conn, 4))
    if size > limit or (exact is not None and size != exact):
        raise ValueError("invalid frame size")
    return read_exact(conn, size)


def send(conn, data):
    if len(data) > MAX_FRAME:
        raise ValueError("frame exceeds limit")
    conn.sendall(struct.pack("<I", len(data)))
    conn.sendall(data)


def tensor_bytes(dimensions):
    if len(dimensions) > 8 or any(not isinstance(x, int) or x <= 0 for x in dimensions):
        raise ValueError("invalid static tensor dimensions")
    size = 4 * math.prod(dimensions)
    if size > MAX_FRAME:
        raise ValueError("tensor exceeds frame limit")
    return size


def validate_tensor_budget(shapes):
    total = 0
    for shape in shapes:
        total += tensor_bytes(shape)
        if total > MAX_REQUEST_BYTES:
            raise ValueError("aggregate tensor size exceeds request limit")
    return total


def descriptors(conn):
    count, = struct.unpack("<I", recv(conn, exact=4))
    if not 0 < count <= MAX_TENSORS:
        raise ValueError("invalid tensor count")
    result = {}
    for _ in range(count):
        name = recv(conn, limit=4096).decode("utf8")
        raw = recv(conn, limit=64)
        if not name or name in result or len(raw) % 8:
            raise ValueError("invalid tensor descriptor")
        dimensions = list(struct.unpack("<" + "Q" * (len(raw) // 8), raw))
        tensor_bytes(dimensions)
        result[name] = dimensions
        validate_tensor_budget(result.values())
    return result


def model_key(xml, weights):
    h = hashlib.sha256(struct.pack("<I", len(xml)))
    h.update(xml)
    h.update(weights)
    return h.digest()


def validate_profile(events, provider):
    compute = [e.get("args", {}) for e in events
               if e.get("cat") == "Node"
               and e.get("name", "").endswith("_kernel_time")
               and e.get("args", {}).get("op_name") in COMPUTE_OPS]
    if not compute or any(e.get("provider") != provider for e in compute):
        raise RuntimeError("neural network compute operators were not assigned to CUDA")


def bind_tensors(desc, aliases, metadata):
    mapping = {}
    for name, shape in desc.items():
        key = aliases[name]
        meta = metadata[key]
        if meta.type != "tensor(float)" or meta.shape != shape:
            raise ValueError("FP32 tensor shape mismatch: " + name)
        mapping[name] = key
    if len(set(mapping.values())) != len(mapping) or set(mapping.values()) != set(metadata):
        raise ValueError("tensor names do not match the IR model")
    return mapping


def check_cuda_device(device):
    # Check the driver before constructing an ONNX Runtime CUDA session.
    try:
        driver = ctypes.CDLL("libcuda.so.1")
    except OSError as exc:
        raise RuntimeError("NVIDIA CUDA driver library is unavailable") from exc
    driver.cuInit.argtypes = [ctypes.c_uint]
    driver.cuInit.restype = ctypes.c_int
    driver.cuDeviceGetCount.argtypes = [ctypes.POINTER(ctypes.c_int)]
    driver.cuDeviceGetCount.restype = ctypes.c_int
    result = driver.cuInit(0)
    if result != 0:
        raise RuntimeError("NVIDIA CUDA driver initialization failed: %d" % result)
    count = ctypes.c_int()
    result = driver.cuDeviceGetCount(ctypes.byref(count))
    if result != 0:
        raise RuntimeError("NVIDIA CUDA device enumeration failed: %d" % result)
    if not 0 <= device < count.value:
        raise RuntimeError("NVIDIA CUDA device %d unavailable; detected %d" % (device, count.value))


class Backend:
    def __init__(self, cpu=False, device=0, cache_size=6, gpu_memory_mib=512, instance_id=""):
        if device < 0 or not 1 <= cache_size <= 64 or gpu_memory_mib < 64:
            raise ValueError("invalid worker resource configuration")
        self.cpu, self.device = cpu, device
        self.instance_id = instance_id.encode("ascii")
        if len(self.instance_id) > 64:
            raise ValueError("invalid instance identifier")
        self.cache_size, self.gpu_memory_mib = cache_size, gpu_memory_mib
        self.provider = "CPUExecutionProvider" if cpu else "CUDAExecutionProvider"
        if self.provider not in ort.get_available_providers():
            raise RuntimeError("required execution provider unavailable: " + self.provider)
        self.cache = OrderedDict()
        self.active = {}
        self.lock = threading.Condition()
        if not cpu:
            check_cuda_device(device)
            # A registered provider alone does not demonstrate access to a CUDA device.
            graph = H.make_graph(
                [H.make_node("MatMul", ["a", "b"], ["c"])], "cuda_health",
                [H.make_tensor_value_info(name, TensorProto.FLOAT, [128, 128]) for name in ("a", "b")],
                [H.make_tensor_value_info("c", TensorProto.FLOAT, [128, 128])])
            model = H.make_model(graph, opset_imports=[H.make_opsetid("", 17)], ir_version=9)
            identity = np.eye(128, dtype=np.float32)
            session = self.session(model)
            result = session.run(["c"], {"a": identity, "b": identity})[0]
            if not np.array_equal(result, identity):
                raise RuntimeError("CUDA startup calculation failed")
            logging.info("CUDA device %d passed startup inference", device)

    def session(self, model):
        with tempfile.TemporaryDirectory(prefix="spcuda-profile-") as temp:
            opts = ort.SessionOptions()
            opts.log_severity_level = 3
            opts.intra_op_num_threads = 2
            opts.inter_op_num_threads = 1
            if not self.cpu:
                opts.enable_profiling = True
                opts.profile_file_prefix = str(Path(temp) / "profile")
            providers = [self.provider] if self.cpu else [
                (self.provider, {"device_id": self.device, "cudnn_conv_algo_search": "HEURISTIC",
                                 "use_tf32": 0, "gpu_mem_limit": self.gpu_memory_mib * 1024**2,
                                 "arena_extend_strategy": "kSameAsRequested"}), "CPUExecutionProvider"]
            session = ort.InferenceSession(model.SerializeToString(), sess_options=opts, providers=providers)
            session.disable_fallback()
            if self.provider not in session.get_providers():
                raise RuntimeError("required execution provider failed to initialize")
            for item in session.get_inputs() + session.get_outputs():
                if item.type != "tensor(float)":
                    raise ValueError("only FP32 external tensors are supported")
                tensor_bytes(item.shape)
            validate_tensor_budget(i.shape for i in session.get_inputs() + session.get_outputs())
            if not self.cpu:
                # Nonzero inputs exercise normalization and avoid degenerate zero vectors.
                feeds = {i.name: np.full(i.shape, 0.125, dtype=np.float32) for i in session.get_inputs()}
                try:
                    results = session.run(None, feeds)
                    if any(not np.isfinite(r).all() for r in results):
                        raise RuntimeError("non-finite GPU warm-up result")
                finally:
                    profile = Path(session.end_profiling())
                validate_profile(json.loads(profile.read_text()), self.provider)
            return session

    def _acquire(self, key):
        self.cache.move_to_end(key)
        self.active[key] += 1
        return self.cache[key]

    def cached(self, key):
        with self.lock:
            return self._acquire(key) if key in self.cache else None

    def release(self, key):
        with self.lock:
            self.active[key] -= 1
            self.lock.notify_all()

    def compile(self, key, xml, weights):
        deadline = time.monotonic() + 120
        with self.lock:
            while True:
                if key in self.cache:
                    return self._acquire(key)
                if len(self.cache) < self.cache_size:
                    break
                victim = next((k for k in self.cache if self.active[k] == 0), None)
                if victim is not None:
                    del self.cache[victim]
                    del self.active[victim]
                    break
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError("all CUDA model sessions are in use")
                self.lock.wait(remaining)
            model, inputs, outputs = convert(xml, weights)
            session = self.session(model)
            value = session, inputs, outputs
            self.cache[key] = value
            self.active[key] = 1
            logging.info("Loaded %s with %s", model.graph.name, self.provider)
            return value

    def connection(self, conn):
        with conn:
            conn.settimeout(180)
            key, value, session = None, None, None
            try:
                command = recv(conn, limit=32)
                if command == b"SPCUDA_HEALTH":
                    send(conn, b"CPU" if self.cpu else b"CUDA")
                    send(conn, self.instance_id)
                    return
                if command != b"SPCUDA2":
                    raise ValueError("unsupported protocol")
                key = bytes(recv(conn, limit=32))
                if len(key) not in (0, 32):
                    raise ValueError("invalid model key")
                value = self.cached(key) if key else None
                send(conn, b"H" if value is not None else b"M")
                if value is None:
                    xml, weights = recv(conn, limit=MAX_XML), recv(conn)
                    calculated = model_key(xml, weights)
                    if key and key != calculated:
                        raise ValueError("model key does not match model bytes")
                    key = calculated
                    value = self.compile(key, xml, weights)
                    del xml, weights
                session, input_alias, output_alias = value
                send(conn, b"")
                send(conn, key)
                send(conn, b"CPU" if self.cpu else b"CUDA")
                ins, outs = descriptors(conn), descriptors(conn)
                validate_tensor_budget(list(ins.values()) + list(outs.values()))
                input_map = bind_tensors(ins, input_alias, {i.name: i for i in session.get_inputs()})
                output_map = bind_tensors(outs, output_alias, {i.name: i for i in session.get_outputs()})
                send(conn, b"")
                action = recv(conn, exact=1)
                if action == b"L":
                    return
                if action != b"I":
                    raise ValueError("invalid inference request")
                feeds = {input_map[name]: np.frombuffer(recv(conn, exact=tensor_bytes(shape)),
                         dtype="<f4").reshape(shape) for name, shape in ins.items()}
                results = session.run(list(output_map.values()), feeds)
                encoded = []
                for (name, shape), output in zip(outs.items(), results):
                    if list(output.shape) != shape or output.dtype != np.float32 or not np.isfinite(output).all():
                        raise ValueError("invalid inference output: " + name)
                    encoded.append(np.ascontiguousarray(output, dtype="<f4").tobytes())
                send(conn, b"")
                for raw in encoded:
                    send(conn, raw)
            except EOFError:
                return
            except Exception as exc:
                logging.exception("CUDA request failed")
                try:
                    send(conn, str(exc).encode()[:4096] or b"CUDA request failed")
                except OSError:
                    pass
            finally:
                if value is not None:
                    # Drop local references before allowing eviction.
                    value = session = None
                    self.release(key)


def socket_lock(path):
    fd = os.open(str(path) + ".lock", os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_uid != os.geteuid() or info.st_mode & 0o077:
            raise ValueError("unsafe worker lock")
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return fd
    except BaseException:
        os.close(fd)
        raise


def clear_stale_socket(path):
    try:
        info = path.lstat()
    except FileNotFoundError:
        return
    if not stat.S_ISSOCK(info.st_mode) or info.st_uid != os.geteuid():
        raise ValueError("refusing to replace a non-worker socket path")
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as check:
        check.settimeout(1)
        try:
            check.connect(str(path))
        except ConnectionRefusedError:
            path.unlink()
        else:
            raise RuntimeError("worker already running")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--socket", type=Path, default=DEFAULT_SOCKET)
    ap.add_argument("--gid", type=int, default=os.getgid())
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--cache-size", type=int, default=6)
    ap.add_argument("--gpu-memory-mib", type=int, default=512)
    ap.add_argument("--max-clients", type=int, default=8)
    ap.add_argument("--cpu-test", action="store_true")
    ap.add_argument("--check-only", action="store_true")
    ap.add_argument("--instance-id", default="")
    args = ap.parse_args()
    if not 1 <= args.max_clients <= 32:
        ap.error("max-clients must be between 1 and 32")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    def shutdown(_signal, _frame):
        raise SystemExit(0)
    signal.signal(signal.SIGTERM, shutdown)
    if args.check_only:
        Backend(args.cpu_test, args.device, args.cache_size, args.gpu_memory_mib, args.instance_id)
        return
    fd = socket_lock(args.socket)
    try:
        clear_stale_socket(args.socket)
        backend = Backend(args.cpu_test, args.device, args.cache_size, args.gpu_memory_mib, args.instance_id)
        limit = threading.BoundedSemaphore(args.max_clients)
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as server:
            server.bind(str(args.socket))
            try:
                os.chown(args.socket, -1, args.gid)
                args.socket.chmod(0o660)
                server.listen(64)
                logging.info("Listening at %s using %s", args.socket, backend.provider)
                while True:
                    limit.acquire()
                    try:
                        conn, _ = server.accept()
                    except BaseException:
                        limit.release()
                        raise

                    def handle(sock):
                        try:
                            backend.connection(sock)
                        finally:
                            limit.release()

                    try:
                        threading.Thread(target=handle, args=(conn,), daemon=True).start()
                    except BaseException:
                        conn.close()
                        limit.release()
                        raise
            finally:
                args.socket.unlink(missing_ok=True)
    finally:
        os.close(fd)


if __name__ == "__main__":
    main()
