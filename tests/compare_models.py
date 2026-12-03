# SPDX-License-Identifier: GPL-3.0-only
"""Compare the original runtime against the adapter on real Photos models."""
import ctypes as C
from contextlib import ExitStack
import os
from pathlib import Path
import sys
import tempfile
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from install import registry
from probe import API, P, PP, I, Z, models


def infer(api, core, path, device, seed):
    with ExitStack() as stack:
        network = api.alloc(stack, "network", "core_read_network", core, str(path).encode(), b"")
        ins, outs = api.names(network, "input"), api.names(network, "output")
        for kind, names in (("input", ins), ("output", outs)):
            for name in names:
                api.call("network_set_" + kind + "_precision", network, name, 10)
        executable = api.alloc(stack, "exec_network", "core_load_network", core, network,
                               device.encode(), C.byref((P * 3)()))
        request = api.alloc(stack, "infer_request", "exec_network_create_infer_request", executable)
        rng = np.random.default_rng(seed)
        for name in ins:
            with ExitStack() as buf:
                ptr, size = api.buffer(buf, request, name)
                array = rng.normal(0, 0.5, size//4).astype(np.float32)
                C.memmove(ptr, array.ctypes.data, size)
        api.call("infer_request_infer", request)
        results = {}
        for name in outs:
            with ExitStack() as buf:
                ptr, size = api.buffer(buf, request, name)
                results[name] = np.frombuffer(C.string_at(ptr, size), dtype=np.float32).copy()
        return results


def main():
    root, plugin = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
    lib = root / "usr/lib"
    api = API(lib / "libinference_engine_c_api.so")
    with tempfile.TemporaryDirectory() as temp, ExitStack() as stack:
        xml = Path(temp) / "plugins.xml"
        xml.write_bytes(registry((lib / "plugins.xml").read_bytes(), lib, plugin, True))
        core = api.alloc(stack, "core", "core_create", str(xml).encode())
        for model in models(root / "models"):
            for seed in (11, 39):
                expected = infer(api, core, model, "CPU", seed)
                actual = infer(api, core, model, "CUDA", seed)
                if expected.keys() != actual.keys():
                    raise AssertionError("output names differ")
                for key in expected:
                    np.testing.assert_allclose(actual[key], expected[key], rtol=0.015, atol=0.003,
                                               err_msg=str(model) + ": " + key.decode())
                    print("PASS", model.name, key.decode(), "seed", seed,
                          "max_error", np.max(np.abs(expected[key]-actual[key])), flush=True)


if __name__ == "__main__":
    main()
