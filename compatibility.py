#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Identify the installed inference libraries and models used for validation."""
import argparse
import hashlib
import json
import re
import xml.etree.ElementTree as ET
from pathlib import Path

from probe import models

MODEL = "libsynophoto-plugin-model.so"
PLATFORM = "libsynophoto-plugin-platform.so"
LIB_PREFIXES = ("libinference_engine", "libngraph.so", "libMKLDNNPlugin.so",
                "libtbb.so", "libtbbmalloc.so")


def is_library_name(name, basename):
    return re.fullmatch(re.escape(basename) + r"(?:\.[0-9]+)*", name) is not None


def library_family(lib, basename):
    return sorted(p for p in lib.iterdir() if is_library_name(p.name, basename))


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def fingerprint(root):
    root = root.resolve(strict=True)
    lib = root / "usr/lib"
    model_dir = root / "models"
    for directory in (lib, model_dir):
        target = directory.resolve(strict=True)
        if not target.is_dir() or root not in target.parents:
            raise ValueError("invalid Photos package directory: " + str(directory))

    def package_file(path):
        target = path.resolve(strict=True)
        if not target.is_file() or root not in target.parents:
            raise ValueError("invalid Photos package file: " + str(path))
        return target

    candidates = library_family(lib, MODEL)
    if not candidates:
        raise ValueError("missing Photos model library in " + str(lib))
    candidates += library_family(lib, PLATFORM)
    candidates += [lib / name for name in ("libinference_engine.so", "libinference_engine_c_api.so", "plugins.xml")]
    candidates += [p for p in lib.iterdir() if p.name.startswith(LIB_PREFIXES)
                   and (p.is_file() or p.is_symlink())]
    registry = ET.parse(package_file(lib / "plugins.xml"))
    for plugin in registry.findall("./plugins/plugin"):
        location = plugin.get("location")
        if not location:
            raise ValueError("missing plugin location in plugins.xml")
        path = lib / location
        if plugin.get("name") == "CPU" or path.is_file() or path.is_symlink():
            candidates.append(path if root in path.parents else package_file(path))
    config = model_dir / "model_conf.json"
    if config.is_file() or config.is_symlink():
        candidates.append(config)
    for model in models(model_dir):
        candidates.extend((model, model.with_suffix(".bin")))
    result = {}
    hashes = {}
    for path in sorted(set(candidates)):
        target = package_file(path)
        if target not in hashes:
            hashes[target] = sha256(target)
        result[str(path.relative_to(root))] = {
            "sha256": hashes[target], "target": str(target.relative_to(root)),
        }
    return {"schema": 2, "files": result}


def verify_compatibility(root, manifest=None):
    """Describe the release reference match and return the preflight snapshot."""
    actual = fingerprint(root)
    if manifest is None:
        print("Checking runtime compatibility of the installed Photos package", flush=True)
        return actual
    expected = json.loads(manifest.read_text())
    if not isinstance(expected, dict) or expected.get("schema") not in (1, 2):
        raise ValueError("unsupported compatibility manifest")
    files = expected.get("files")
    if not isinstance(files, dict) or not files:
        raise ValueError("empty or invalid compatibility manifest file list")
    for name, entry in files.items():
        if (not isinstance(entry, dict) or not isinstance(entry.get("target"), str)
                or not isinstance(entry.get("sha256"), str)
                or not re.fullmatch(r"[a-f0-9]{64}", entry["sha256"])):
            raise ValueError("invalid compatibility manifest entry: " + name)
    if expected["schema"] == 1:
        # Older releases recorded only a subset of the installed libraries.
        matches = all(actual["files"].get(name) == entry for name, entry in files.items())
    else:
        matches = files == actual["files"]
    if matches:
        print("Installed files match the release reference; checking runtime compatibility", flush=True)
    else:
        print("Installed files differ from the release reference; checking runtime compatibility", flush=True)
    return actual


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(fingerprint(args.root), sort_keys=True, indent=2) + "\n")


if __name__ == "__main__":
    main()
