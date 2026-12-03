#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Install or remove the Synology Photos CUDA adapter."""
import argparse
import fcntl
import hashlib
import json
import os
import pathlib
import pwd
import shutil
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET

from patch import ELF, IE_LOAD, CUDA_LOAD, platform_patch, model_patch

BASE = pathlib.Path(__file__).resolve().parent
LIBRARY = "libspcuda.so"
PLUGIN = "libspcuda_backend.so"
PLATFORM = "libsynophoto-plugin-platform.so"
MODEL = "libsynophoto-plugin-model.so"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def atomic(path, data, mode=0o644, owner=None):
    fd, temp = tempfile.mkstemp(dir=str(path.parent), prefix=".spcuda-")
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fchmod(stream.fileno(), mode)
            if owner is not None:
                os.fchown(stream.fileno(), *owner)
            os.fsync(stream.fileno())
        os.replace(temp, path)
    finally:
        if os.path.exists(temp):
            os.unlink(temp)


def metadata(path):
    s = path.stat()
    return (s.st_mode & 0o7777, (s.st_uid, s.st_gid))


def registry(data, lib, plugin, absolute=False):
    root = ET.fromstring(data)
    items = root.find("plugins")
    if root.tag != "ie" or items is None:
        raise ValueError("unexpected Inference Engine plugins.xml format")
    names = [node.attrib.get("name") for node in items.findall("plugin")]
    if "CPU" not in names or "CUDA" in names:
        raise ValueError("expected CPU and no existing CUDA plugin registration")
    if absolute:
        for item in items.findall("plugin"):
            location = pathlib.Path(item.attrib["location"])
            if not location.is_absolute():
                item.set("location", str(lib / location))
    ET.SubElement(items, "plugin", name="CUDA", location=str(plugin))
    return ET.tostring(root, encoding="utf-8", xml_declaration=True)


def prepare(lib, plugin, shim):
    if not plugin.is_file() or not shim.is_file():
        raise ValueError("CUDA plugin and compiled adapter must be regular files")
    model = (lib / MODEL).resolve(strict=True)
    engine = ELF((lib / "libinference_engine.so").read_bytes())
    engine.symbol(IE_LOAD, True)
    ELF(shim.read_bytes()).symbol(CUDA_LOAD, True)
    ELF(plugin.read_bytes()).symbol(b"CreatePluginEngine", True)
    # Preserve symlinks; patch each distinct real library exactly once.
    changes = {}
    candidates = [lib / (MODEL + suffix) for suffix in ("", ".1", ".1.0")]
    for file in candidates:
        if file.is_file():
            target = file.resolve()
            if target.parent != lib:
                raise ValueError("model library points outside package library directory")
            if target not in changes:
                changes[target] = model_patch(target.read_bytes(), legacy=not (lib / PLATFORM).is_file())
    for file in [lib / (PLATFORM + s) for s in ("", ".1", ".1.0")]:
        if file.is_file():
            target = file.resolve()
            if target.parent != lib:
                raise ValueError("platform library points outside package library directory")
            if target not in changes:
                changes[target] = platform_patch(target.read_bytes())
    if model not in changes:
        raise ValueError("missing model library")
    xml = (lib / "plugins.xml").resolve(strict=True)
    if xml.parent != lib:
        raise ValueError("plugins.xml points outside package library directory")
    changes[xml] = registry(xml.read_bytes(), lib, lib / PLUGIN)
    for path, source in [(lib / LIBRARY, shim), (lib / PLUGIN, plugin)]:
        if path.exists() or path.is_symlink():
            raise ValueError("existing file requires uninstall: " + str(path))
        changes[path] = source.read_bytes()
    return changes


def preflight(root, lib, plugin, user):
    # A separate process isolates legacy runtime crashes from the installer.
    with tempfile.TemporaryDirectory(prefix="spcuda-check-") as temp:
        path = pathlib.Path(temp)
        path.chmod(0o755)
        xml = path / "plugins.xml"
        xml.write_bytes(registry((lib / "plugins.xml").read_bytes(), lib, plugin, True))
        cmd = [sys.executable, str(BASE / "probe.py"), "--lib", str(lib),
               "--xml", str(xml), "--models", str(root / "models")]
        env = os.environ.copy()
        env.pop("SPCUDA_TEST_CPU", None)
        env["SPCUDA_STRICT"] = "1"
        env["LD_LIBRARY_PATH"] = str(lib) + (":" + env["LD_LIBRARY_PATH"] if env.get("LD_LIBRARY_PATH") else "")
        if user:
            pwd.getpwnam(user)
            cmd = ["sudo", "-u", user, "env", "-u", "SPCUDA_TEST_CPU", "SPCUDA_STRICT=1", "LD_LIBRARY_PATH=" + env["LD_LIBRARY_PATH"]] + cmd
        subprocess.run(cmd, env=env, check=True, timeout=600)


def service(action):
    subprocess.run(["synopkgctl", action, "SynologyPhotos"], check=True, timeout=180)


def verify(lib, manifest, field):
    for name, item in manifest.items():
        path = lib / name
        expected = item[field]
        if expected is None:
            if path.exists() or path.is_symlink():
                raise ValueError("unexpected file: " + str(path))
        elif path.is_symlink() or not path.is_file() or digest(path.read_bytes()) != expected:
            raise ValueError("file changed: " + str(path) + "; do not restore across Photos updates")


def restore(lib, backup, manifest):
    for name, item in manifest.items():
        path = lib / name
        if item["original"] is None:
            if path.exists():
                path.unlink()
        else:
            data = (backup / name).read_bytes()
            if digest(data) != item["original"]:
                raise ValueError("backup checksum mismatch: " + name)
            atomic(path, data, item["mode"], tuple(item["owner"]))


def install(args, root, lib, backup):
    if backup.exists():
        raise ValueError("backup already exists; use status or uninstall first")
    changes = prepare(lib, args.plugin.resolve(), args.shim.resolve())
    print("ABI check passed; testing original models on CUDA", flush=True)
    preflight(root, lib, args.plugin.resolve(), args.service_user)
    backup.mkdir(mode=0o700, parents=True)
    manifest = {}
    for path, replacement in changes.items():
        original = path.read_bytes() if path.is_file() else None
        mode, owner = metadata(path) if original is not None else (0o755, (0, 0))
        manifest[path.name] = dict(original=digest(original) if original is not None else None,
                                   installed=digest(replacement), mode=mode, owner=owner)
        if original is not None:
            atomic(backup / path.name, original, 0o600)
    atomic(backup / "manifest.json", json.dumps(manifest, indent=2).encode(), 0o600)
    stopped = False
    modified = False
    try:
        service("stop")
        stopped = True
        verify(lib, manifest, "original")
        modified = True
        for path, data in changes.items():
            info = manifest[path.name]
            atomic(path, data, info["mode"], tuple(info["owner"]))
        verify(lib, manifest, "installed")
        service("start")
    except BaseException:
        if modified:
            service("stop")
            restore(lib, backup, manifest)
            verify(lib, manifest, "original")
        if stopped:
            service("start")
        shutil.rmtree(backup)
        raise
    print("CUDA adapter installed; inspect system logs for CUDA network loads")


def uninstall(lib, backup):
    manifest = json.loads((backup / "manifest.json").read_text())
    verify(lib, manifest, "installed")
    for name, item in manifest.items():
        if item["original"] is not None and digest((backup / name).read_bytes()) != item["original"]:
            raise ValueError("backup checksum mismatch: " + name)
    service("stop")
    try:
        restore(lib, backup, manifest)
        verify(lib, manifest, "original")
    finally:
        service("start")
    shutil.rmtree(backup)
    print("Original Photos files restored")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action", choices=["check", "install", "uninstall", "status"])
    ap.add_argument("--root", type=pathlib.Path, default=pathlib.Path("/var/packages/SynologyPhotos/target"))
    ap.add_argument("--backup", type=pathlib.Path, default=pathlib.Path("/var/packages/SynologyPhotos/var/nvidia-patch"))
    ap.add_argument("--plugin", type=pathlib.Path, default=BASE / PLUGIN)
    ap.add_argument("--shim", type=pathlib.Path, default=BASE / LIBRARY)
    ap.add_argument("--service-user", default=None, help="run model preflight under this DSM account")
    args = ap.parse_args()
    root = args.root.resolve(strict=True)
    lib = (root / "usr/lib").resolve(strict=True)
    backup = args.backup.resolve()
    if args.action in ("install", "uninstall") and os.geteuid() != 0:
        ap.error("run this operation as root")
    if args.action == "check":
        prepare(lib, args.plugin.resolve(), args.shim.resolve())
        preflight(root, lib, args.plugin.resolve(), args.service_user)
        return
    if args.action == "status":
        if not backup.exists():
            print("Not installed")
            return
        manifest = json.loads((backup / "manifest.json").read_text())
        verify(lib, manifest, "installed")
        print("Installed; all patched files match the saved manifest")
        return
    backup.parent.mkdir(parents=True, exist_ok=True)
    with (backup.parent / ".nvidia-patch.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.action == "install":
            install(args, root, lib, backup)
        else:
            uninstall(lib, backup)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
        sys.exit("Error: " + str(exc))
