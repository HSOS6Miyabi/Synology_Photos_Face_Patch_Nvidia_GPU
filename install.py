#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Install, inspect or restore the Synology Photos CUDA adapter."""
import argparse
import base64
import errno
import fcntl
import hashlib
import json
import os
import pathlib
import pwd
import shutil
import stat
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET

from patch import ELF, IE_LOAD, CUDA_LOAD, platform_patch, model_patch
from compatibility import fingerprint, is_library_name, library_family, verify_compatibility
from probe import models

BASE = pathlib.Path(__file__).resolve().parent
STATE = pathlib.Path("/var/lib/synophoto-cuda")
LEGACY_BACKUP = pathlib.Path("/var/packages/SynologyPhotos/var/nvidia-patch")
LIBRARY = "libspcuda.so"
PLUGIN = "libspcuda_backend.so"
PLATFORM = "libsynophoto-plugin-platform.so"
MODEL = "libsynophoto-plugin-model.so"


def is_patch_file(name):
    return (name in (LIBRARY, PLUGIN, "plugins.xml")
            or is_library_name(name, MODEL) or is_library_name(name, PLATFORM))


def digest(data):
    return hashlib.sha256(data).hexdigest()


def sync_dir(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def atomic(path, data, mode=0o644, owner=None, attrs=None):
    fd, temp = tempfile.mkstemp(dir=str(path.parent), prefix=".spcuda-")
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
            stream.flush()
            if owner is not None:
                os.fchown(stream.fileno(), *owner)
            os.fchmod(stream.fileno(), mode)
            for key, value in (attrs or {}).items():
                os.setxattr(stream.fileno(), key, base64.b64decode(value, validate=True))
            os.fsync(stream.fileno())
        os.replace(temp, path)
        sync_dir(path.parent)
    finally:
        if os.path.exists(temp):
            os.unlink(temp)


def metadata(path):
    s = path.stat()
    attrs = {}
    try:
        for key in os.listxattr(path):
            attrs[key] = base64.b64encode(os.getxattr(path, key)).decode("ascii")
    except OSError as exc:
        if exc.errno not in (errno.ENOTSUP, errno.EOPNOTSUPP):
            raise
    return s.st_mode & 0o7777, (s.st_uid, s.st_gid), attrs


def registry(data, lib, plugin, absolute=False):
    root = ET.fromstring(data)
    items = root.find("plugins")
    if root.tag != "ie" or items is None:
        raise ValueError("unexpected Inference Engine plugins.xml format")
    names = [node.attrib.get("name") for node in items.findall("plugin")]
    if "CPU" not in names or "CUDA" in names or len(names) != len(set(names)):
        raise ValueError("expected unique plugin registrations, including CPU but not CUDA")
    if absolute:
        for item in items.findall("plugin"):
            location = pathlib.Path(item.attrib["location"])
            if not location.is_absolute():
                item.set("location", str(lib / location))
    ET.SubElement(items, "plugin", name="CUDA", location=str(plugin))
    return ET.tostring(root, encoding="utf-8", xml_declaration=True)


def prepare(lib, plugin, shim, snapshot=None):
    """Generate replacements from the exact originals recorded in snapshot."""
    snapshot = {} if snapshot is None else snapshot

    def original(path):
        if path not in snapshot:
            if path.is_symlink() or not path.is_file():
                raise ValueError("expected regular package file: " + str(path))
            data = path.read_bytes()
            snapshot[path] = (data, metadata(path))
        return snapshot[path][0]

    def resolve(path):
        target = path.resolve(strict=True)
        if target.parent != lib:
            raise ValueError("library points outside package library directory: " + str(path))
        snapshot[("link", path)] = target
        return target

    if not plugin.is_file() or not shim.is_file():
        raise ValueError("CUDA plugin and compiled adapter must be regular files")
    plugin_data, shim_data = plugin.read_bytes(), shim.read_bytes()
    engine_path = resolve(lib / "libinference_engine.so")
    engine = ELF(original(engine_path))
    engine.symbol(IE_LOAD, True)
    engine_names = {p.name.encode() for p in library_family(lib, "libinference_engine.so")
                    if p.resolve(strict=True) == engine_path}
    ELF(shim_data).symbol(CUDA_LOAD, True)
    ELF(plugin_data).symbol(b"CreatePluginEngine", True)
    changes = {}
    platforms = library_family(lib, PLATFORM)
    model_libs = library_family(lib, MODEL)
    if not model_libs:
        raise ValueError("missing Photos model library")
    for base, paths in ((MODEL, model_libs), (PLATFORM, platforms)):
        for path in paths:
            target = resolve(path)
            if not is_library_name(target.name, base):
                raise ValueError("unexpected Photos library link target: " + str(path))
            if target in changes:
                continue
            data = original(target)
            changes[target] = (model_patch(data, legacy=not platforms, engine_names=engine_names)
                               if base == MODEL else platform_patch(data))
    xml = resolve(lib / "plugins.xml")
    changes[xml] = registry(original(xml), lib, lib / PLUGIN)
    for path, data in ((lib / LIBRARY, shim_data), (lib / PLUGIN, plugin_data)):
        if path.exists() or path.is_symlink():
            raise ValueError("existing file requires uninstall: " + str(path))
        snapshot[path] = (None, (0o755, (0, 0), {}))
        changes[path] = data
    if any(not is_patch_file(p.name) for p in changes):
        raise ValueError("unsupported package library filename")
    return changes


def stage_plan(path, lib, changes, snapshot):
    """Reproduce the install plan and its library aliases in a private directory."""
    for target, data in changes.items():
        if target.name != "plugins.xml":
            staged = path / target.name
            staged.write_bytes(data)
            staged.chmod(0o644)
    for key, target in snapshot.items():
        if isinstance(key, tuple) and target in changes:
            alias = key[1]
            if alias != target:
                (path / alias.name).symlink_to(target.name)

    xml = path / "plugins.xml"
    xml.write_bytes(registry(snapshot[lib / "plugins.xml"][0], lib, path / PLUGIN, True))
    xml.chmod(0o644)
    model_dsos = sorted(path / p.name for p in changes if is_library_name(p.name, MODEL))
    platform_dsos = sorted(path / p.name for p in changes if is_library_name(p.name, PLATFORM))
    return xml, model_dsos, platform_dsos


def preflight(root, lib, changes, user, snapshot):
    with tempfile.TemporaryDirectory(prefix="spcuda-check-") as temp:
        path = pathlib.Path(temp)
        if os.statvfs(path).f_flag & getattr(os, "ST_NOEXEC", 8):
            raise ValueError("Preflight requires an executable temporary filesystem; set TMPDIR to an executable shared temporary directory, for example /volume1/@tmp")
        path.chmod(0o755)
        xml, model_dsos, platform_dsos = stage_plan(path, lib, changes, snapshot)
        script = path / "probe.py"
        shutil.copyfile(BASE / "probe.py", script)
        script.chmod(0o644)
        verifier = path / "spcuda-verify"
        shutil.copyfile(BASE / verifier.name, verifier)
        verifier.chmod(0o755)
        model_dir = root / "models"
        sample = min(models(model_dir), key=lambda p: p.with_suffix(".bin").stat().st_size)

        # Run both programs with the service account, staged libraries first and CUDA required.
        command = ["env", "-u", "SPCUDA_TEST_CPU", "-u", "SPCUDA_SOCKET", "SPCUDA_STRICT=1",
                   "LD_LIBRARY_PATH=" + os.pathsep.join(map(str, (path, lib)))]
        if user:
            pwd.getpwnam(user)
            command = ["sudo", "-u", user, "--"] + command
        for model in model_dsos:
            for platform in platform_dsos or [None]:
                arguments = [verifier, xml, sample, model, path / LIBRARY]
                if platform is not None:
                    arguments.append(platform)
                subprocess.run(command + arguments, cwd=path, check=True, timeout=180)
        subprocess.run(command + [sys.executable, "-I", script, "--lib", lib, "--xml", xml,
                                  "--models", model_dir, "--shim", path / LIBRARY],
                       cwd=path, check=True, timeout=600)


def validated_plan(args, root, lib):
    identity = verify_compatibility(root, args.compatibility)
    snapshot = {}
    changes = prepare(lib, args.plugin.resolve(), args.shim.resolve(), snapshot)
    preflight(root, lib, changes, args.service_user, snapshot)
    if (root / "usr/lib").resolve(strict=True) != lib or fingerprint(root) != identity:
        raise ValueError("Photos libraries or models changed during compatibility testing")
    return identity, changes, snapshot


SYNOPKG = "/usr/syno/bin/synopkg"


def package_state():
    result = subprocess.run([SYNOPKG, "status", "SynologyPhotos"],
                            capture_output=True, text=True, timeout=30)
    try:
        doc = json.loads(result.stdout)
        status = doc.get("status") if isinstance(doc, dict) else None
    except (ValueError, TypeError):
        status = None
    if status in ("starting", "stopping", "start_pending", "stop_pending"):
        return "transition"
    if status in ("running", "started") and result.returncode == 0:
        return "running"
    if status in ("stop", "stopped") and result.returncode in (0, 3, 7, 17):
        return "stopped"
    if status is not None:
        # A failed or broken package must be explicitly stopped before its
        # files are restored. Never infer that it is inactive from an error.
        return "failed"
    if result.returncode == 0:
        return "running"
    if result.returncode in (3, 17):
        return "stopped"
    if result.returncode == 55:
        return "transition"
    return "failed"


def service_running():
    state = package_state()
    if state not in ("running", "stopped"):
        raise RuntimeError("Photos is not in a stable running or stopped state: " + state)
    return state == "running"


def service(action):
    if action not in ("start", "stop"):
        raise ValueError("invalid package service action")
    desired = "running" if action == "start" else "stopped"
    deadline = time.monotonic() + 180
    current = package_state()
    while current == "transition" and time.monotonic() < deadline:
        time.sleep(1)
        current = package_state()
    if current == desired:
        return
    if current == "transition":
        raise RuntimeError("Photos package transition did not finish")
    result = subprocess.run([SYNOPKG, action, "SynologyPhotos"],
                            capture_output=True, text=True, timeout=180)
    if result.returncode:
        raise RuntimeError("Photos package %s failed (%d): %s" %
                           (action, result.returncode, (result.stdout + result.stderr).strip()))
    try:
        doc = json.loads(result.stdout)
    except ValueError:
        doc = None
    if isinstance(doc, dict) and (doc.get("success") is False or
                                  isinstance(doc.get("error"), dict) and doc["error"].get("code", 0) != 0):
        raise RuntimeError("Photos package %s failed: %s" % (action, result.stdout.strip()))
    deadline = time.monotonic() + 180
    while time.monotonic() < deadline:
        current = package_state()
        if current == desired:
            return
        if current == "failed" and action == "start":
            raise RuntimeError("Photos failed to start")
        time.sleep(1)
    raise RuntimeError("Photos did not reach requested service state: " + action)

def file_digest(path):
    if path.is_symlink():
        raise ValueError("unexpected symlink: " + str(path))
    if not path.exists():
        return None
    if not path.is_file():
        raise ValueError("unexpected file type: " + str(path))
    return digest(path.read_bytes())


def verify(lib, manifest, field):
    for name, item in manifest.items():
        expected = (item["original"], item["installed"]) if field == "either" else (item[field],)
        if file_digest(lib / name) not in expected:
            raise ValueError("file changed: " + str(lib / name) + "; do not restore across Photos updates")


def check_backups(backup, manifest):
    for name, item in manifest.items():
        if item["original"] is not None and file_digest(backup / name) != item["original"]:
            raise ValueError("backup checksum mismatch: " + name)


def restore(lib, backup, manifest):
    check_backups(backup, manifest)
    for name, item in manifest.items():
        path = lib / name
        if item["original"] is None:
            if path.exists():
                path.unlink()
                sync_dir(lib)
        else:
            atomic(path, (backup / name).read_bytes(), item["mode"],
                   tuple(item["owner"]), item.get("attrs"))


def manifest_document(backup):
    if backup.is_symlink() or (backup / "manifest.json").is_symlink():
        raise ValueError("unsafe backup path")
    info = backup.stat()
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != 0 or info.st_mode & 0o077:
        raise ValueError("backup must be a private root-owned directory")
    info = (backup / "manifest.json").stat()
    if not stat.S_ISREG(info.st_mode) or info.st_uid != 0 or info.st_mode & 0o077:
        raise ValueError("manifest must be a private root-owned file")
    doc = json.loads((backup / "manifest.json").read_text())
    if not isinstance(doc, dict):
        raise ValueError("invalid manifest document")
    return doc


def load_manifest(lib, backup):
    doc = manifest_document(backup)
    if "files" in doc:
        if doc.get("phase", "installed") not in ("installing", "installed", "restoring"):
            raise ValueError("invalid transaction phase")
        if not isinstance(doc.get("was_running", True), bool):
            raise ValueError("invalid saved service state")
        if doc.get("version") != 1 or doc.get("target") != str(lib):
            raise ValueError("backup belongs to a different Photos installation")
        manifest = doc["files"]
        links = doc.get("links", {})
        if not isinstance(links, dict) or any(
            not is_patch_file(name) and name != "libinference_engine.so" for name in links
        ):
            raise ValueError("invalid manifest link table")
        for name, target in links.items():
            if not isinstance(target, str) or pathlib.Path(target).name != target:
                raise ValueError("invalid manifest link target")
            if (lib / name).resolve(strict=True) != lib / target:
                raise ValueError("package library link changed: " + name)
        if "engine_sha256" in doc:
            engine = (lib / "libinference_engine.so").resolve(strict=True)
            if file_digest(engine) != doc["engine_sha256"]:
                raise ValueError("Photos inference engine changed; do not restore across updates")
    else:
        manifest = doc
    if not isinstance(manifest, dict) or not manifest or not all(map(is_patch_file, manifest)):
        raise ValueError("invalid backup manifest")
    if not {LIBRARY, PLUGIN, "plugins.xml"}.issubset(manifest) or not any(
        name.startswith(MODEL) for name in manifest
    ):
        raise ValueError("incomplete backup manifest")
    for name, item in manifest.items():
        for field in ("original", "installed"):
            val = item[field]
            if val is None and field == "original" and name in (LIBRARY, PLUGIN):
                continue
            if not isinstance(val, str) or len(val) != 64 or any(c not in "0123456789abcdef" for c in val):
                raise ValueError("invalid manifest checksum")
        if not isinstance(item["mode"], int) or not 0 <= item["mode"] <= 0o7777:
            raise ValueError("invalid manifest file mode")
        if len(item["owner"]) != 2 or any(not isinstance(x, int) or x < 0 for x in item["owner"]):
            raise ValueError("invalid manifest file owner")
    return manifest


def remove_backup(backup):
    trash = pathlib.Path(tempfile.mkdtemp(prefix=".spcuda-removed-", dir=str(backup.parent)))
    os.rename(backup, trash)
    sync_dir(backup.parent)
    shutil.rmtree(trash)
    sync_dir(backup.parent)


def update_transaction(backup, phase, running):
    doc = manifest_document(backup)
    if "files" not in doc:
        raise ValueError("legacy backup requires its original installer")
    doc["phase"], doc["was_running"] = phase, running
    atomic(backup / "manifest.json", json.dumps(doc, indent=2).encode(), 0o600)


def save_backup(lib, backup, snapshot, changes, running=True):
    staging = pathlib.Path(tempfile.mkdtemp(prefix=".spcuda-backup-", dir=str(backup.parent)))
    manifest = {}
    try:
        for path, replacement in changes.items():
            data, (mode, owner, attrs) = snapshot[path]
            manifest[path.name] = dict(original=digest(data) if data is not None else None,
                                       installed=digest(replacement), mode=mode, owner=list(owner), attrs=attrs)
            if data is not None:
                atomic(staging / path.name, data, 0o600)
        links = {key[1].name: value.name for key, value in snapshot.items() if isinstance(key, tuple)}
        engine = lib / links["libinference_engine.so"]
        doc = dict(version=1, target=str(lib), files=manifest, links=links,
                   engine_sha256=digest(snapshot[engine][0]), phase="installing",
                   was_running=running)
        atomic(staging / "manifest.json", json.dumps(doc, indent=2).encode(), 0o600)
        if backup.exists() or backup.is_symlink():
            raise ValueError("backup already exists")
        os.rename(staging, backup)
        sync_dir(backup.parent)
    finally:
        if staging.exists():
            shutil.rmtree(staging)
    return manifest


def install(args, root, lib, backup):
    if backup.exists() or backup.is_symlink():
        raise ValueError("backup already exists; use status, uninstall or recover first")
    identity, changes, snapshot = validated_plan(args, root, lib)
    backup.parent.mkdir(parents=True, exist_ok=True)
    running = service_running()
    manifest = save_backup(lib, backup, snapshot, changes, running)
    stopped = False
    modified = False
    try:
        service("stop")
        stopped = True
        if (root / "usr/lib").resolve(strict=True) != lib or fingerprint(root) != identity:
            raise ValueError("Photos libraries or models changed before installation")
        current = {}
        if prepare(lib, args.plugin.resolve(), args.shim.resolve(), current) != changes or current != snapshot:
            raise ValueError("Photos files or installation payload changed during preflight")
        verify(lib, manifest, "original")
        modified = True
        for path, data in changes.items():
            info = manifest[path.name]
            atomic(path, data, info["mode"], tuple(info["owner"]), info["attrs"])
        verify(lib, manifest, "installed")
        if load_manifest(lib, backup) != manifest:
            raise ValueError("installation manifest changed")
        if running:
            service("start")
        update_transaction(backup, "installed", running)
    except BaseException:
        if modified:
            service("stop")
            if load_manifest(lib, backup) != manifest:
                raise ValueError("installation manifest changed")
            verify(lib, manifest, "either")
            restore(lib, backup, manifest)
            verify(lib, manifest, "original")
        # Retain the journal if stopping, restoration or starting the service fails.
        if stopped:
            if running:
                service("start")
            remove_backup(backup)
        raise
    print("CUDA adapter installed; inspect system logs for CUDA network loads")


def uninstall(lib, backup, recover=False):
    manifest = load_manifest(lib, backup)
    verify(lib, manifest, "either" if recover else "installed")
    check_backups(backup, manifest)
    doc = manifest_document(backup)
    # Recovery of an interrupted transaction uses its saved service state.
    # A deliberate uninstall preserves the current state instead.
    if recover and doc.get("phase") in ("installing", "restoring"):
        running = doc.get("was_running", True)
    else:
        try:
            running = service_running()
        except RuntimeError:
            if not recover:
                raise
            running = doc.get("was_running", True)
    if "files" in doc:
        update_transaction(backup, "restoring", running)
    service("stop")
    # Verify again after the service has stopped.
    try:
        if load_manifest(lib, backup) != manifest:
            raise ValueError("backup manifest changed during service stop")
        verify(lib, manifest, "either" if recover else "installed")
        check_backups(backup, manifest)
    except BaseException:
        if running:
            service("start")
        raise
    restore(lib, backup, manifest)
    verify(lib, manifest, "original")
    if running:
        service("start")
    remove_backup(backup)
    print("Original Photos files restored")


def state_parent(path):
    """Create root-controlled state directories; reject writable ancestors."""
    path = path.resolve()
    for parent in reversed((path, *path.parents)):
        if not parent.exists():
            parent.mkdir(mode=0o755)
        s = parent.stat()
        if not stat.S_ISDIR(s.st_mode) or s.st_uid != 0 or s.st_mode & 0o022:
            raise ValueError("unsafe state directory: " + str(parent))
    return path


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action", choices=["check", "install", "uninstall", "recover", "status"])
    ap.add_argument("--root", type=pathlib.Path, default=pathlib.Path("/var/packages/SynologyPhotos/target"))
    ap.add_argument("--backup", type=pathlib.Path, default=STATE / "backup")
    ap.add_argument("--plugin", type=pathlib.Path, default=BASE / PLUGIN)
    ap.add_argument("--shim", type=pathlib.Path, default=BASE / LIBRARY)
    reference = BASE / "compatibility.json"
    ap.add_argument("--compatibility", type=pathlib.Path,
                    default=reference if reference.is_file() else None,
                    help="reference package fingerprint for reporting")
    ap.add_argument("--service-user", default=None, help="DSM account used by the Photos worker")
    args = ap.parse_args()
    # Keep the DSM target link so that a package replacement is visible after preflight.
    root = args.root.absolute()
    lib = (root / "usr/lib").resolve(strict=True)
    if args.backup == STATE / "backup" and not args.backup.exists() and LEGACY_BACKUP.exists():
        ap.error("previous release detected; uninstall it using its original installer before upgrading")
    if args.backup.is_symlink():
        ap.error("backup must not be a symlink")
    backup = args.backup.parent.resolve() / args.backup.name
    if args.action in ("install", "uninstall", "recover") and os.geteuid() != 0:
        ap.error("run this operation as root")
    if args.action in ("check", "install"):
        if args.service_user is None:
            args.service_user = "SynologyPhotos"
        pwd.getpwnam(args.service_user)
    if args.action == "check":
        validated_plan(args, root, lib)
        print("Photos libraries and models passed CUDA compatibility checks")
        return
    if args.action == "status":
        if not backup.exists():
            print("Not installed")
            return
        manifest = load_manifest(lib, backup)
        if manifest_document(backup).get("phase", "installed") != "installed":
            verify(lib, manifest, "either")
            print("Installation incomplete or restoration pending; run recover")
            return
        try:
            verify(lib, manifest, "installed")
        except ValueError:
            verify(lib, manifest, "either")
            print("Installation incomplete or restoration pending; run recover")
            return
        print("Installed; all patched files match the saved manifest")
        return
    state_parent(backup.parent)
    lock_path = backup.parent / ".nvidia-patch.lock"
    fd = os.open(lock_path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "r+") as lock:
        s = os.fstat(lock.fileno())
        if not stat.S_ISREG(s.st_mode) or s.st_uid != 0 or s.st_nlink != 1 or s.st_mode & 0o077:
            raise ValueError("unsafe installation lock")
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.action == "install":
            install(args, root, lib, backup)
        else:
            uninstall(lib, backup, recover=args.action == "recover")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, RuntimeError, subprocess.SubprocessError) as exc:
        sys.exit("Error: " + str(exc))
