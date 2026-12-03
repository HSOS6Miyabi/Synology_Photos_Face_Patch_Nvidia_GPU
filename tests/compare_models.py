# SPDX-License-Identifier: GPL-3.0-only
"""Compare the original runtime against the adapter on real Photos models."""
import argparse
import ctypes as C
from contextlib import ExitStack
import os
import signal
import socket
import time
from pathlib import Path
import sys
import tempfile
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from install import registry
from probe import API, Config, P, Z, models


class Dimensions(C.Structure):
    _fields_ = [("ranks", Z), ("dims", Z * 8)]


class InputShape(C.Structure):
    _fields_ = [("name", C.c_char_p), ("shape", Dimensions)]


class InputShapes(C.Structure):
    _fields_ = [("shapes", C.POINTER(InputShape)), ("shape_num", Z)]


def infer(api, core, path, device, seed, dimensions=None, async_mode=False, before_infer=None):
    with ExitStack() as stack:
        network = api.alloc(stack, "network", "core_read_network", core, str(path).encode(), b"")
        ins, outs = api.names(network, "input"), api.names(network, "output")
        if dimensions is not None:
            assert len(ins) == 1
            shape = InputShape(ins[0], Dimensions(len(dimensions), (Z * 8)(*dimensions)))
            api.call("network_reshape", network, InputShapes(C.pointer(shape), 1))
        for kind, names in (("input", ins), ("output", outs)):
            for name in names:
                api.call("network_set_" + kind + "_precision", network, name, 10)
        config = Config(b"ENFORCE_BF16", b"NO", None) if device == "CPU" else Config()
        executable = api.alloc(stack, "exec_network", "core_load_network", core, network,
                               device.encode(), C.byref(config))
        request = api.alloc(stack, "infer_request", "exec_network_create_infer_request", executable)
        rng = np.random.default_rng(seed)
        for name in ins:
            with ExitStack() as buf:
                ptr, size = api.buffer(buf, request, name)
                array = rng.normal(0, 0.5, size//4).astype(np.float32)
                C.memmove(ptr, array.ctypes.data, size)
        if before_infer:
            before_infer()
        if async_mode:
            api.call("infer_request_infer_async", request)
            api.call("infer_request_wait", request, -1)
        else:
            api.call("infer_request_infer", request)
        results = {}
        for name in outs:
            with ExitStack() as buf:
                ptr, size = api.buffer(buf, request, name)
                results[name] = np.frombuffer(C.string_at(ptr, size), dtype=np.float32).copy()
        return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("plugin", type=Path)
    parser.add_argument("--kill-worker", type=int)
    args = parser.parse_args()
    root, plugin = args.root.resolve(), args.plugin.resolve()
    lib = root / "usr/lib"
    api = API(lib / "libinference_engine_c_api.so")
    api.bind("ie_network_reshape", [P, InputShapes])
    api.bind("ie_infer_request_infer_async", [P])
    api.bind("ie_infer_request_wait", [P, C.c_int64])
    with tempfile.TemporaryDirectory() as temp, ExitStack() as stack:
        xml = Path(temp) / "plugins.xml"
        xml.write_bytes(registry((lib / "plugins.xml").read_bytes(), lib, plugin, True))
        core = api.alloc(stack, "core", "core_create", str(xml).encode())
        failures = []
        for model in models(root / "models"):
            cases = [(11, None, False), (39, None, True)]
            if model.name == "PNet.xml":
                cases.append((21, [1, 3, 128, 96], True))
            if model.name in ("RNet.xml", "ONet.xml"):
                size = 24 if model.name == "RNet.xml" else 48
                cases.append((31, [4, 3, size, size], True))
            for seed, dimensions, async_mode in cases:
                expected = infer(api, core, model, "CPU", seed, dimensions, async_mode)
                actual = infer(api, core, model, "CUDA", seed, dimensions, async_mode)
                if expected.keys() != actual.keys():
                    raise AssertionError("output names differ")
                for key in expected:
                    err = np.abs(expected[key] - actual[key])
                    largest = int(np.argmax(err))
                    print(model.name, key.decode(), "seed", seed, "shape", dimensions,
                          "max_error", float(err[largest]), "expected", float(expected[key][largest]),
                          "actual", float(actual[key][largest]), flush=True)
                    try:
                        np.testing.assert_allclose(actual[key], expected[key], rtol=0.015, atol=0.003,
                                                   err_msg=str(model) + ": " + key.decode())
                    except AssertionError as e:
                        failures.append(str(e))
        if failures:
            raise AssertionError("\n".join(failures))
        for model in models(root / "models"):
            api.infer(core, model, "CPU")
            api.infer(core, model, "CUDA")
        if args.kill_worker:
            model = next(p for p in models(root / "models") if p.name == "PNet.xml")
            expected = infer(api, core, model, "CPU", 47)
            def disconnect():
                os.kill(args.kill_worker, signal.SIGTERM)
                for _ in range(100):
                    try:
                        with socket.socket(socket.AF_UNIX) as s:
                            s.connect(os.environ["SPCUDA_SOCKET"])
                    except OSError:
                        return
                    time.sleep(0.05)
                raise RuntimeError("worker still listening")
            os.environ.pop("SPCUDA_STRICT", None)
            actual = infer(api, core, model, "CUDA", 47, before_infer=disconnect)
            for key in expected:
                np.testing.assert_allclose(actual[key], expected[key], rtol=0.015, atol=0.003)
            print("PASS CPU recovery after worker disconnect", flush=True)


if __name__ == "__main__":
    main()
