#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Deploy the local CUDA worker, preserving the previous container until ready."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import pwd
import stat
import subprocess
import sys
import time

BASE = Path(__file__).resolve().parent
STATE = Path("/var/lib/synophoto-cuda")
NAME = "synophoto-cuda"
PREVIOUS = NAME + ".previous"
IMAGE = NAME + ":2"
ALLOWED_IMAGES = {NAME + ":1", IMAGE}


class Docker:
    def call(self, *args, timeout=180, capture=False):
        result = subprocess.run(["docker", *map(str, args)], timeout=timeout,
                                text=True, capture_output=capture, check=True)
        return result.stdout.strip() if capture else None

    def inspect(self, name):
        result = subprocess.run(["docker", "container", "inspect", name],
                                capture_output=True, text=True, timeout=30)
        if result.returncode:
            if "No such container" in result.stderr or "No such object" in result.stderr:
                return None
            raise RuntimeError("docker inspect failed: " + result.stderr.strip())
        return json.loads(result.stdout)[0]

    def ready(self, container, socket):
        state = self.inspect(container)
        if not state or not state["State"]["Running"] or not socket.is_socket():
            return False
        code = ("import socket,sys; s=socket.socket(socket.AF_UNIX); "
                "s.settimeout(2); s.connect(sys.argv[1]); s.close()")
        try:
            self.call("exec", container, "python3", "-c", code, socket, timeout=5, capture=True)
        except (OSError, subprocess.SubprocessError):
            return False
        return True


def setup_state(state, gid):
    for path, mode, group in ((state, 0o755, 0), (state / "run", 0o750, gid)):
        path.mkdir(mode=mode, exist_ok=True)
        info = path.lstat()
        if not stat.S_ISDIR(info.st_mode) or info.st_uid != 0 or info.st_mode & 0o022:
            raise ValueError("unsafe worker directory: " + str(path))
        os.chown(path, 0, group)
        os.chmod(path, mode)
    lock = os.open(state / "deployment.lock", os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    try:
        info = os.fstat(lock)
        if not stat.S_ISREG(info.st_mode) or info.st_uid != 0 or info.st_nlink != 1 or info.st_mode & 0o077:
            raise ValueError("unsafe worker deployment lock")
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return lock
    except BaseException:
        os.close(lock)
        raise


def deploy(docker, state, gid, device, cache, memory, ready_timeout=120):
    directory = state / "run"
    old = docker.inspect(NAME)
    previous = docker.inspect(PREVIOUS)
    if previous is not None:
        raise RuntimeError("previous worker deployment remains; inspect " + PREVIOUS + " before retrying")
    if old is not None and old["Config"]["Image"] not in ALLOWED_IMAGES:
        raise RuntimeError("container name is already in use by another image")
    old_running = old is not None and old["State"]["Running"]
    # Build and test the replacement before interrupting the old service.
    docker.call("build", "-t", IMAGE, BASE, timeout=1800)
    docker.call("run", "--rm", "--gpus", "all", "--network", "none",
                "--security-opt", "no-new-privileges", "--cap-drop", "ALL", IMAGE,
                "--device", device, "--cache-size", cache,
                "--gpu-memory-mib", memory, "--check-only")
    renamed = False
    candidate = None
    try:
        if old is not None:
            docker.call("rename", NAME, PREVIOUS)
            renamed = True
            if old_running:
                docker.call("stop", PREVIOUS)
        candidate = docker.call(
            "create", "--restart", "unless-stopped", "--name", NAME, "--gpus", "all",
            "--network", "none", "--security-opt", "no-new-privileges",
            "--cap-drop", "ALL", "--cap-add", "CHOWN", "--pids-limit", 256,
            "--log-opt", "max-size=10m", "--log-opt", "max-file=3",
            "-v", str(directory) + ":" + str(directory), IMAGE,
            "--socket", directory / "worker.sock", "--gid", gid, "--device", device,
            "--cache-size", cache, "--gpu-memory-mib", memory, capture=True)
        if not candidate:
            raise RuntimeError("docker create did not return a container ID")
        docker.call("start", candidate)
        deadline = time.monotonic() + ready_timeout
        while time.monotonic() < deadline:
            if docker.ready(candidate, directory / "worker.sock"):
                break
            time.sleep(1)
        else:
            raise RuntimeError("CUDA worker did not become ready")
    except BaseException:
        if candidate:
            try:
                docker.call("logs", "--tail", 100, candidate)
            except (OSError, subprocess.SubprocessError):
                pass
            docker.call("rm", "-f", candidate)
        if renamed:
            docker.call("rename", PREVIOUS, NAME)
            if old_running:
                docker.call("start", NAME)
        raise
    # A ready replacement is now in service. Do not remove it if old-container
    # cleanup fails; retaining the previous stopped container is safe.
    if renamed:
        docker.call("rm", PREVIOUS)
    print("CUDA worker ready", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("account")
    ap.add_argument("device", type=int, nargs="?", default=0)
    ap.add_argument("cache", type=int, nargs="?", default=6)
    ap.add_argument("memory", type=int, nargs="?", default=512)
    args = ap.parse_args()
    if os.geteuid() != 0:
        ap.error("run as root")
    if args.device < 0 or not 1 <= args.cache <= 64 or args.memory < 64:
        ap.error("invalid device, cache size or GPU memory limit")
    gid = pwd.getpwnam(args.account).pw_gid
    lock = setup_state(STATE, gid)
    try:
        deploy(Docker(), STATE, gid, args.device, args.cache, args.memory)
    finally:
        os.close(lock)


if __name__ == "__main__":
    try:
        main()
    except (OSError, KeyError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
        sys.exit("Error: " + str(exc))
