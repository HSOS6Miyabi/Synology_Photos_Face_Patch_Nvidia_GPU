#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Record and validate the official Photos files covered by integration tests."""
import argparse
import hashlib
import json
from pathlib import Path

from probe import models

PACKAGE_VERSION = "1.9.1-10928"
LIB_PREFIXES = (
    "libsynophoto-plugin-model.so",
    "libsynophoto-plugin-platform.so",
    "libinference_engine",
    "libngraph.so",
    "libMKLDNNPlugin.so",
    "libtbb.so",
    "libtbbmalloc.so",
)
REQUIRED = (
    "libsynophoto-plugin-model.so",
    "libsynophoto-plugin-platform.so",
    "libinference_engine.so",
    "libinference_engine_c_api.so",
    "libMKLDNNPlugin.so",
    "plugins.xml",
)


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def fingerprint(root):
    root = root.resolve(strict=True)
    lib = (root / "usr/lib").resolve(strict=True)
    candidates = [lib / name for name in REQUIRED]
    candidates += [p for p in lib.iterdir()
                   if p.name.startswith(LIB_PREFIXES) and (p.is_file() or p.is_symlink())]
    for model in models(root / "models"):
        candidates.extend((model, model.with_suffix(".bin")))
    result = {}
    hashes = {}
    for path in sorted(set(candidates)):
        target = path.resolve(strict=True)
        if not target.is_file() or root not in target.parents:
            raise ValueError("invalid Photos package file: " + str(path))
        if target not in hashes:
            hashes[target] = sha256(target)
        result[str(path.relative_to(root))] = {
            "sha256": hashes[target], "target": str(target.relative_to(root)),
        }
    return {"schema": 1, "package_version": PACKAGE_VERSION, "files": result}


def verify_compatibility(root, manifest):
    expected = json.loads(manifest.read_text())
    actual = fingerprint(root)
    if expected != actual:
        if expected.get("schema") != 1 or expected.get("package_version") != PACKAGE_VERSION:
            raise ValueError("unsupported compatibility manifest")
        old, new = expected.get("files", {}), actual["files"]
        changed = sorted(key for key in set(old) | set(new) if old.get(key) != new.get(key))
        raise ValueError("Photos package differs from tested " + PACKAGE_VERSION + ": " + ", ".join(changed[:10]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(fingerprint(args.root), sort_keys=True, indent=2) + "\n")


if __name__ == "__main__":
    main()
