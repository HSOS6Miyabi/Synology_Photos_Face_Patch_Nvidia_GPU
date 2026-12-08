#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Deploy and recover the local CUDA inference container."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import pwd
import socket
import stat
import struct
import subprocess
import sys
import tempfile
import time
import uuid

from image_bundle import IMAGE, IMAGE_ID, MANIFEST, ensure_image, image_info, verify_image

BASE = Path(__file__).resolve().parent
STATE = Path("/var/lib/synophoto-cuda")
NAME = "synophoto-cuda"
PREVIOUS = NAME + ".previous"
ALLOWED_IMAGES = {NAME + ":1", IMAGE}
WORKER_LABEL = "org.spcuda.worker"
TRANSACTION_LABEL = "org.spcuda.deployment"
JOURNAL = "deployment.json"


class Docker:
    def call(self, *args, timeout=180, capture=False):
        result = subprocess.run(["docker", *map(str, args)], timeout=timeout,
                                text=True, capture_output=capture, check=True)
        return result.stdout.strip() if capture else None

    def inspect(self, name):
        result = subprocess.run(["docker", "container", "inspect", name],
                                capture_output=True, text=True, timeout=30,
                                env=dict(os.environ, LC_ALL="C"))
        if result.returncode:
            if "No such container" in result.stderr or "No such object" in result.stderr:
                return None
            raise RuntimeError("docker inspect failed: " + result.stderr.strip())
        return json.loads(result.stdout)[0]

    def ready(self, container, path, token, provider="CUDA"):
        state = self.inspect(container)
        if not state or not state["State"]["Running"] or not path.is_socket():
            return False
        # The readiness response identifies the newly created worker, not a
        # different process that happens to listen at the same socket.
        try:
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as conn:
                conn.settimeout(2)
                conn.connect(str(path))
                peer = conn.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, 12)
                if struct.unpack("3i", peer)[1] != 0:
                    return False
                request = b"SPCUDA_HEALTH"
                conn.sendall(struct.pack("<I", len(request)) + request)
                with conn.makefile("rb") as stream:
                    def frame():
                        header = stream.read(4)
                        if len(header) != 4:
                            raise ValueError("incomplete health response")
                        size, = struct.unpack("<I", header)
                        if size > 128:
                            raise ValueError("oversized health response")
                        data = stream.read(size)
                        if len(data) != size:
                            raise ValueError("incomplete health response")
                        return data
                    return frame() == provider.encode() and frame() == token.encode()
        except (OSError, ValueError):
            return False


def sync_directory(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def safe_directory(path, mode):
    path.mkdir(mode=mode, exist_ok=True)
    info = path.lstat()
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != 0 or info.st_mode & 0o022:
        raise ValueError("unsafe worker directory: " + str(path))


def setup_state(state, gid=None):
    safe_directory(state, 0o755)
    # A restrictive administrator umask must not prevent the Photos account
    # traversing to run/worker.sock. Journals and locks remain private files.
    state.chmod(0o755)
    lock = os.open(state / "deployment.lock", os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    try:
        info = os.fstat(lock)
        if not stat.S_ISREG(info.st_mode) or info.st_uid != 0 or info.st_nlink != 1 or info.st_mode & 0o077:
            raise ValueError("unsafe worker deployment lock")
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        directory = state / "run"
        if not directory.exists():
            if directory.is_symlink():
                raise ValueError("unsafe worker directory")
            directory.mkdir(mode=0o750)
            if gid is not None:
                os.chown(directory, 0, gid)
            sync_directory(state)
        safe_directory(directory, 0o750)
        return lock
    except BaseException:
        os.close(lock)
        raise


def write_journal(state, data):
    fd, temp = tempfile.mkstemp(prefix=".deployment-", dir=state)
    try:
        with os.fdopen(fd, "w") as stream:
            json.dump(data, stream, sort_keys=True)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp, state / JOURNAL)
        sync_directory(state)
    finally:
        if os.path.exists(temp):
            os.unlink(temp)


def read_journal(state):
    path = state / JOURNAL
    try:
        info = path.lstat()
    except FileNotFoundError:
        return None
    if not stat.S_ISREG(info.st_mode) or info.st_uid != os.geteuid() or info.st_nlink != 1 or info.st_mode & 0o077:
        raise ValueError("unsafe deployment journal")
    doc = json.loads(path.read_text())
    if not isinstance(doc, dict) or doc.get("version") != 1:
        raise ValueError("invalid deployment journal")
    token = doc.get("token")
    if not isinstance(token, str) or len(token) != 32 or any(c not in "0123456789abcdef" for c in token):
        raise ValueError("invalid deployment identifier")
    if doc.get("phase") not in ("replacing", "committed"):
        raise ValueError("invalid deployment phase")
    if doc.get("old_id") is not None and not isinstance(doc["old_id"], str):
        raise ValueError("invalid previous container identifier")
    if not isinstance(doc.get("old_running"), bool) or any(
        not isinstance(doc.get(name), int) or doc[name] < 0 for name in ("old_gid", "old_mode")
    ) or doc["old_mode"] > 0o777:
        raise ValueError("invalid saved deployment state")
    if doc["phase"] == "committed" and not isinstance(doc.get("candidate_id"), str):
        raise ValueError("invalid committed container identifier")
    return doc


def delete_journal(state):
    (state / JOURNAL).unlink()
    sync_directory(state)


def running(info):
    return bool(info and (info["State"]["Running"] or info["State"].get("Restarting", False)))


def transaction_owner(info, token):
    return bool(info and (info["Config"].get("Labels") or {}).get(TRANSACTION_LABEL) == token)


def recover(docker, state, provider="CUDA"):
    doc = read_journal(state)
    if doc is None:
        return
    current, previous = docker.inspect(NAME), docker.inspect(PREVIOUS)
    old_id = doc.get("old_id")
    # Refuse to act on containers introduced outside this deployment.
    if previous and (not old_id or previous["Id"] != old_id):
        raise RuntimeError("unexpected previous container; manual inspection required")
    is_candidate = transaction_owner(current, doc["token"])
    if current and not is_candidate and current["Id"] != old_id:
        raise RuntimeError("unexpected current container; manual inspection required")
    if doc["phase"] == "committed":
        if current and (not is_candidate or current["Id"] != doc["candidate_id"]):
            raise RuntimeError("committed worker container changed; manual inspection required")
        if not previous:
            # Cleanup already finished; a subsequently stopped/removed worker
            # can be recreated by the next deployment.
            delete_journal(state)
            return
        if current and docker.ready(current["Id"], state / "run" / "worker.sock", doc["token"], provider):
            docker.call("rm", previous["Id"])
            delete_journal(state)
            return
        # The old container still exists. Recover it if the committed
        # replacement is no longer healthy (e.g. after a host restart).
        doc["phase"] = "replacing"
        write_journal(state, doc)
    # An uncommitted replacement is rolled back, including a create/rename
    # command that succeeded before its caller received the result.
    if old_id and not previous and (not current or current["Id"] != old_id):
        raise RuntimeError("previous worker container is missing")
    if is_candidate:
        try:
            docker.call("logs", "--tail", 100, current["Id"])
        except (OSError, subprocess.SubprocessError):
            pass
        docker.call("rm", "-f", current["Id"])
    directory = state / "run"
    os.chown(directory, -1, doc["old_gid"])
    os.chmod(directory, doc["old_mode"])
    sync_directory(directory)
    if previous:
        docker.call("rename", previous["Id"], NAME)
    if old_id:
        restored = docker.inspect(NAME)
        if not restored or restored["Id"] != old_id:
            raise RuntimeError("previous container identity changed")
        if doc["old_running"] and not running(restored):
            docker.call("start", old_id)
        elif not doc["old_running"] and running(restored):
            docker.call("stop", old_id)
    delete_journal(state)


def is_worker(info):
    config = info["Config"]
    image = config.get("Image", "")
    if image in ALLOWED_IMAGES:
        return True
    return bool(IMAGE_ID.fullmatch(image) and info.get("Image") == image and
                (config.get("Labels") or {}).get(WORKER_LABEL) == "1")


def gpu_arguments(mode):
    if mode == "native":
        return ["--gpus", "all"]
    if mode != "gpu-pv":
        raise ValueError("unknown GPU transport")
    if not stat.S_ISCHR(os.stat("/dev/dxg").st_mode):
        raise ValueError("GPU-PV requires /dev/dxg")
    for path in ("/usr/lib/wsl/lib", "/usr/lib/wsl/drivers"):
        if not Path(path).is_dir():
            raise ValueError("GPU-PV library directory missing: " + path)
    if not Path("/usr/lib/wsl/lib/libcuda.so.1").is_file():
        raise ValueError("GPU-PV CUDA driver library missing")
    return ["--device", "/dev/dxg:/dev/dxg", "--mount",
            "type=bind,src=/usr/lib/wsl/lib,dst=/usr/lib/wsl/lib,readonly",
            "--mount", "type=bind,src=/usr/lib/wsl/drivers,dst=/usr/lib/wsl/drivers,readonly",
            "--env", "LD_LIBRARY_PATH=/usr/lib/wsl/lib:/usr/local/cuda/lib64"]


def deploy(docker, state, gid, device, cache, memory, image, ready_timeout=120, provider="CUDA", gpu_mode="native"):
    gpu = gpu_arguments(gpu_mode)
    directory = state / "run"
    recover(docker, state, provider)
    old, previous = docker.inspect(NAME), docker.inspect(PREVIOUS)
    if previous is not None:
        raise RuntimeError("untracked previous worker; inspect " + PREVIOUS + " before retrying")
    if old is not None and not is_worker(old):
        raise RuntimeError("container name is already in use by another image")
    if not IMAGE_ID.fullmatch(image):
        raise ValueError("deployment requires a verified local image ID")
    docker.call("run", "--rm", "--pull", "never", *gpu, "--network", "none",
                "--security-opt", "no-new-privileges", "--cap-drop", "ALL", image,
                "--device", device, "--cache-size", cache,
                "--gpu-memory-mib", memory, "--check-only")
    info = directory.stat()
    token = uuid.uuid4().hex
    doc = dict(version=1, token=token, phase="replacing",
               old_id=old["Id"] if old else None, old_running=running(old),
               old_gid=info.st_gid, old_mode=stat.S_IMODE(info.st_mode))
    write_journal(state, doc)
    try:
        if old is not None:
            docker.call("rename", old["Id"], PREVIOUS)
            docker.call("stop", old["Id"])
        os.chown(directory, -1, gid)
        os.chmod(directory, 0o750)
        sync_directory(directory)
        candidate = docker.call(
            "create", "--restart", "unless-stopped", "--name", NAME,
            "--label", TRANSACTION_LABEL + "=" + token, "--label", WORKER_LABEL + "=1",
            "--pull", "never", *gpu,
            "--network", "none", "--security-opt", "no-new-privileges",
            "--cap-drop", "ALL", "--cap-add", "CHOWN", "--pids-limit", 256,
            "--log-opt", "max-size=10m", "--log-opt", "max-file=3",
            "-v", str(directory) + ":" + str(directory), image,
            "--socket", directory / "worker.sock", "--gid", gid, "--device", device,
            "--cache-size", cache, "--gpu-memory-mib", memory, "--instance-id", token,
            capture=True)
        current = docker.inspect(NAME)
        if not candidate or not transaction_owner(current, token) or current["Id"] != candidate:
            raise RuntimeError("created worker identity could not be verified")
        docker.call("start", candidate)
        deadline = time.monotonic() + ready_timeout
        while time.monotonic() < deadline:
            if docker.ready(candidate, directory / "worker.sock", token, provider):
                break
            time.sleep(1)
        else:
            raise RuntimeError("CUDA worker did not become ready")
        doc.update(phase="committed", candidate_id=candidate)
        write_journal(state, doc)
    except BaseException:
        recover(docker, state, provider)
        raise
    recover(docker, state, provider)
    current = docker.inspect(NAME)
    if not current or current["Id"] != candidate or not docker.ready(candidate, directory / "worker.sock", token, provider):
        raise RuntimeError("replacement worker is unavailable")
    print("CUDA worker ready", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("account", nargs="?")
    ap.add_argument("device", type=int, nargs="?", default=0)
    ap.add_argument("cache", type=int, nargs="?", default=6)
    ap.add_argument("memory", type=int, nargs="?", default=512)
    ap.add_argument("--recover", action="store_true", help="resume or roll back interrupted deployment")
    ap.add_argument("--gpu-mode", choices=("native", "gpu-pv"), default="native",
                    help="native NVIDIA Container Toolkit or Hyper-V /dev/dxg GPU-PV")
    ap.add_argument("--image-dir", type=Path, default=BASE.parent,
                    help="directory containing the Release image parts")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--offline", action="store_true", help="use only an installed image or local image archive")
    mode.add_argument("--build", action="store_true", help="build the image from source (requires network)")
    args = ap.parse_args()
    if os.geteuid() != 0:
        ap.error("run as root")
    if not args.recover and not args.account:
        ap.error("Photos service account required")
    if args.device < 0 or not 1 <= args.cache <= 64 or args.memory < 64:
        ap.error("invalid device, cache size or GPU memory limit")
    gid = pwd.getpwnam(args.account).pw_gid if args.account else None
    lock = setup_state(STATE, gid)
    try:
        if args.recover:
            recover(Docker(), STATE)
        else:
            docker = Docker()
            recover(docker, STATE)
            if args.build:
                docker.call("build", "-t", IMAGE, BASE, timeout=1800)
                identity = verify_image(image_info(IMAGE))
            else:
                identity = ensure_image(BASE.parent / MANIFEST, args.image_dir.resolve(), offline=args.offline)
            deploy(docker, STATE, gid, args.device, args.cache, args.memory, identity, gpu_mode=args.gpu_mode)
    finally:
        os.close(lock)


if __name__ == "__main__":
    try:
        main()
    except (OSError, KeyError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
        sys.exit("Error: " + str(exc))
