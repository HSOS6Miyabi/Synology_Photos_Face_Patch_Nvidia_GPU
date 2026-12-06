#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Run inference on the original Inference Engine C API and CUDA plugin."""
import argparse
import ctypes as C
import json
import math
import os
import random
import re
import xml.etree.ElementTree as ET
from pathlib import Path
from contextlib import ExitStack

P = C.c_void_p
PP = C.POINTER(P)
S = C.c_char_p
Z = C.c_size_t
I = C.c_int


class Config(C.Structure):
    _fields_ = [("name", S), ("value", S), ("next", P)]


class Dimensions(C.Structure):
    _fields_ = [("ranks", Z), ("dims", Z * 8)]


class InputShape(C.Structure):
    _fields_ = [("name", S), ("shape", Dimensions)]


class InputShapes(C.Structure):
    _fields_ = [("shapes", C.POINTER(InputShape)), ("shape_num", Z)]


class API:
    def __init__(self, lib):
        self.lib = C.CDLL(str(lib), mode=C.RTLD_GLOBAL)
        self.bind("ie_c_api_version", [], P)
        self.bind("ie_version_free", [PP], None)
        version = P(self.lib.ie_c_api_version())
        if version:
            print("Inference Engine build:", C.string_at(version).decode(errors="replace"), flush=True)
            self.lib.ie_version_free(C.byref(version))
        self.bind("ie_core_create", [S, PP])
        self.bind("ie_core_read_network", [P, S, S, PP])
        self.bind("ie_core_load_network", [P, P, S, P, PP])
        self.bind("ie_exec_network_create_infer_request", [P, PP])
        self.bind("ie_infer_request_infer", [P])
        self.bind("ie_infer_request_infer_async", [P])
        self.bind("ie_infer_request_wait", [P, C.c_int64])
        self.bind("ie_network_reshape", [P, InputShapes])
        self.bind("ie_infer_request_get_blob", [P, S, PP])
        self.bind("ie_blob_byte_size", [P, C.POINTER(I)])
        self.bind("ie_blob_get_buffer", [P, PP])
        for kind in ("input", "output"):
            self.bind("ie_network_get_" + kind + "s_number", [P, C.POINTER(Z)])
            self.bind("ie_network_get_" + kind + "_name", [P, Z, PP])
            self.bind("ie_network_set_" + kind + "_precision", [P, S, I])
        for name in ("core", "network", "exec_network", "infer_request", "blob", "network_name"):
            self.bind("ie_" + name + "_free", [PP], None)

    def bind(self, name, args, result=I):
        fn = getattr(self.lib, name)
        fn.argtypes, fn.restype = args, result

    def call(self, name, *args):
        result = getattr(self.lib, "ie_" + name)(*args)
        if result != 0:
            raise RuntimeError("%s failed (status %s)" % (name, result))

    def alloc(self, stack, kind, function, *args):
        obj = P()
        self.call(function, *args, C.byref(obj))
        if not obj:
            raise RuntimeError(function + " returned a null handle")
        stack.callback(getattr(self.lib, "ie_" + kind + "_free"), C.byref(obj))
        return obj

    def names(self, network, kind):
        count = Z()
        self.call("network_get_" + kind + "s_number", network, C.byref(count))
        if not 0 < count.value < 1000:
            raise RuntimeError("invalid tensor count")
        out = []
        for idx in range(count.value):
            with ExitStack() as stack:
                name = self.alloc(stack, "network_name", "network_get_" + kind + "_name", network, idx)
                out.append(C.string_at(name))
        return out

    def buffer(self, stack, request, name):
        blob = self.alloc(stack, "blob", "infer_request_get_blob", request, name)
        size, ptr = I(), P()
        self.call("blob_byte_size", blob, C.byref(size))
        self.call("blob_get_buffer", blob, C.byref(ptr))
        if not ptr or size.value <= 0 or size.value % 4:
            raise RuntimeError("invalid FP32 tensor buffer")
        return ptr, size.value

    def infer(self, core, path, device, dimensions=None, async_mode=False):
        with ExitStack() as stack:
            network = self.alloc(stack, "network", "core_read_network", core, str(path).encode(), b"")
            inputs, outputs = self.names(network, "input"), self.names(network, "output")
            if dimensions is not None:
                if len(inputs) != 1:
                    raise ValueError("expected one input for the resized model")
                shape = InputShape(inputs[0], Dimensions(len(dimensions), (Z * 8)(*dimensions)))
                self.call("network_reshape", network, InputShapes(C.pointer(shape), 1))
            for kind, names in (("input", inputs), ("output", outputs)):
                for name in names:
                    self.call("network_set_" + kind + "_precision", network, name, 10)
            config = Config(b"ENFORCE_BF16", b"NO", None) if device == "CPU" else Config()
            executable = self.alloc(stack, "exec_network", "core_load_network", core, network, device.encode(), C.byref(config))
            request = self.alloc(stack, "infer_request", "exec_network_create_infer_request", executable)
            rng = random.Random(123)
            for name in sorted(inputs):
                with ExitStack() as buf:
                    ptr, size = self.buffer(buf, request, name)
                    values = (C.c_float * (size // 4)).from_address(ptr.value)
                    for i in range(size // 4):
                        values[i] = rng.uniform(-0.5, 0.5)
            if async_mode:
                self.call("infer_request_infer_async", request)
                self.call("infer_request_wait", request, -1)
            else:
                self.call("infer_request_infer", request)
            results = {}
            for name in outputs:
                with ExitStack() as buf:
                    ptr, size = self.buffer(buf, request, name)
                    values = tuple((C.c_float * (size // 4)).from_address(ptr.value))
                    if not all(map(math.isfinite, values)):
                        raise RuntimeError("non-finite inference output: " + name.decode())
                    results[name] = values
            print("PASS %s: %s shape=%s" % (device, path, dimensions or "default"), flush=True)
            return results


def configured_models(path):
    """Read network paths from Photos' Inference Engine configuration sections."""
    # Older Photos packages use JSON with C++ comments. Preserve quoted strings.
    tokens = r'"(?:[^"\\]|\\.)*"|//[^\n]*|/\*.*?\*/'
    data = re.sub(tokens, lambda m: " " if m[0].startswith("/") else m[0],
                  path.read_text(encoding="utf-8-sig"), flags=re.DOTALL)
    document = json.loads(data)

    def visit(value, inference=False):
        if isinstance(value, list):
            for item in value:
                yield from visit(item, inference)
        elif isinstance(value, dict):
            for key, item in value.items():
                if inference and key == "model" and isinstance(item, str):
                    model = Path(item)
                    yield model if model.suffix.lower() == ".xml" else Path(item + ".xml")
                else:
                    yield from visit(item, inference or key in ("ie", "openvino"))

    return set(visit(document))


def models(root):
    """Discover the CPU-path OpenVINO networks that the adapter redirects."""
    root = root.resolve(strict=True)
    selected = []
    detection = {"pnet", "rnet", "onet"}
    identities = set()
    openvino_weights = set()

    def checked_file(path):
        target = path.resolve(strict=True)
        if root not in target.parents or not target.is_file():
            raise ValueError("invalid Photos model file: " + str(path))

    def walk_error(error):
        raise error

    for directory, directories, filenames in os.walk(root, onerror=walk_error):
        parent = Path(directory)
        relative = parent.relative_to(root).parts
        # The package includes Intel GPU variants alongside its CPU networks.
        if "gpu" in (part.lower() for part in relative):
            directories.clear()
            continue
        for name in directories:
            child = parent / name
            if child.is_symlink() and root not in child.resolve(strict=True).parents:
                raise ValueError("model directory points outside Photos models: " + str(child))
        in_openvino = "openvino" in (part.lower() for part in relative)
        for name in sorted(filenames):
            path = parent / name
            stem = path.stem.lower()
            if stem == "gpu_model" or stem.endswith("_gpu"):
                continue
            if path.suffix == ".bin" and in_openvino:
                openvino_weights.add(path)
            if path.suffix.lower() != ".xml":
                continue
            checked_file(path)
            required = stem in detection or stem in ("cpu_model", "mobile_face_net")
            weights = path.with_suffix(".bin")
            try:
                graph = ET.parse(path).getroot()
            except ET.ParseError as exc:
                if required or in_openvino or weights.exists():
                    raise ValueError("invalid Photos model XML: " + str(path)) from exc
                continue
            if graph.tag != "net":
                if required:
                    raise ValueError("expected OpenVINO network: " + str(path))
                continue
            if not graph.get("version") or graph.find("layers/layer") is None:
                raise ValueError("invalid OpenVINO network: " + str(path))
            checked_file(weights)
            selected.append(path)
            identities.update((stem, graph.get("name", "").lower()))

    config = root / "model_conf.json"
    if config.is_file() or config.is_symlink():
        checked_file(config)
        found = {p.resolve() for p in selected}
        for name in sorted(configured_models(config)):
            if (root / name).resolve() not in found:
                raise ValueError("missing configured OpenVINO CPU model: " + str(name))

    if not selected:
        raise ValueError("no OpenVINO CPU models found in " + str(root))
    missing_xml = openvino_weights - {p.with_suffix(".bin") for p in selected}
    if missing_xml:
        raise ValueError("missing OpenVINO network XML for " + str(min(missing_xml)))
    if identities & detection and not detection <= identities:
        raise ValueError("incomplete Photos face detector; missing " + ", ".join(sorted(detection - identities)))
    # A recognized package directory must contain a corresponding CPU network
    # even when the package also includes GPU-only or non-OpenVINO models.
    for name, old_names in (("concept/detector", {"cpu_model"}),
                            ("face/detection", detection),
                            ("face/feature_extraction", {"mobile_face_net"})):
        folder = root / name
        if folder.is_dir() and not (old_names & identities or
                                    any(folder.resolve() in p.resolve().parents for p in selected)):
            raise ValueError("missing OpenVINO CPU model for " + str(folder))
    return sorted(selected)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--lib", type=Path, required=True)
    ap.add_argument("--xml", type=Path, required=True)
    ap.add_argument("--models", type=Path, required=True)
    ap.add_argument("--device", default="CUDA", choices=["CUDA", "CPU"])
    ap.add_argument("--shim", type=Path, help="validate dynamic loading of the native dispatch library")
    args = ap.parse_args()
    api = API(args.lib / "libinference_engine_c_api.so")
    if args.shim:
        shim = C.CDLL(str(args.shim.resolve(strict=True)), mode=C.RTLD_LOCAL)
        getattr(shim, "_ZN15InferenceEngine4Core11CudaNetworkERKNS_10CNNNetworkERKNSt7__cxx1112basic_stringIcSt11char_traitsIcESaIcEEERKSt3mapIS9_S9_St4lessIS9_ESaISt4pairISA_S9_EEE")
        print("PASS native dispatch library dynamic loading", flush=True)
    with ExitStack() as stack:
        core = api.alloc(stack, "core", "core_create", str(args.xml).encode())
        for path in models(args.models):
            cases = [(None, False)]
            if path.name == "PNet.xml":
                cases.append(([1, 3, 128, 96], True))
            if path.name in ("ONet.xml", "RNet.xml"):
                size = 48 if path.name == "ONet.xml" else 24
                cases.append(([4, 3, size, size], True))
            for dimensions, async_mode in cases:
                expected = api.infer(core, path, "CPU", dimensions, async_mode)
                if args.device == "CPU":
                    continue
                actual = api.infer(core, path, args.device, dimensions, async_mode)
                if actual.keys() != expected.keys():
                    raise RuntimeError("output names differ: " + str(path))
                for name, reference in expected.items():
                    output = actual[name]
                    if len(output) != len(reference) or any(
                        abs(a - b) > 0.003 + 0.015 * abs(b) for a, b in zip(output, reference)
                    ):
                        raise RuntimeError("CPU/CUDA output mismatch: " + str(path) + " " + name.decode())
                print("PASS numerical comparison: %s shape=%s" % (path, dimensions or "default"), flush=True)


if __name__ == "__main__":
    main()
