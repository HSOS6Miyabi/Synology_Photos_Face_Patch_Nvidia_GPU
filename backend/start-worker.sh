#!/bin/sh
set -eu
cd "$(dirname "$0")"
if [ "$(id -u)" -ne 0 ]; then echo "Run as root" >&2; exit 1; fi
if [ "$#" -lt 1 ] || [ "$#" -gt 4 ]; then
  echo "Usage: sh start-worker.sh PHOTOS_SERVICE_ACCOUNT [CUDA_DEVICE [CACHE_SIZE [GPU_MEMORY_MIB_PER_SESSION]]]" >&2
  exit 1
fi
gid=$(id -g "$1")
device=0
cache=6
memory=512
if [ "$#" -ge 2 ]; then device=$2; fi
if [ "$#" -ge 3 ]; then cache=$3; fi
if [ "$#" -ge 4 ]; then memory=$4; fi
for value in "$device" "$cache" "$memory"; do
  case "$value" in ''|*[!0-9]*) echo "Invalid numeric argument" >&2; exit 1;; esac
done
if [ "$cache" -lt 1 ] || [ "$cache" -gt 64 ] || [ "$memory" -lt 64 ]; then
  echo "Invalid cache size or GPU memory limit" >&2; exit 1
fi
state=/var/lib/synophoto-cuda
dir=$state/run
# The socket directory must survive reboot and must not be writable by clients.
python3 - "$state" "$dir" "$gid" <<'PY'
import os
from pathlib import Path
import stat
import sys
state, run = map(Path, sys.argv[1:3])
gid = int(sys.argv[3])
for path, mode, group in ((state, 0o755, 0), (run, 0o750, gid)):
    try:
        path.mkdir(mode=mode)
    except FileExistsError:
        pass
    info = path.lstat()
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != 0 or info.st_mode & 0o022:
        raise SystemExit("unsafe worker directory: " + str(path))
    os.chown(path, 0, group)
    os.chmod(path, mode)
PY
docker build -t synophoto-cuda:2 .
docker run --rm --gpus all --network none --security-opt no-new-privileges \
  --cap-drop ALL synophoto-cuda:2 --device "$device" --cache-size "$cache" \
  --gpu-memory-mib "$memory" --check-only
if docker container inspect synophoto-cuda >/dev/null 2>&1; then
  image=$(docker inspect -f '{{.Config.Image}}' synophoto-cuda)
  case "$image" in synophoto-cuda:1|synophoto-cuda:2) ;; *)
    echo "Container name synophoto-cuda is already in use by another image" >&2; exit 1;;
  esac
  docker rm -f synophoto-cuda
fi
docker run -d --restart unless-stopped --name synophoto-cuda --gpus all \
  --network none --security-opt no-new-privileges --cap-drop ALL --cap-add CHOWN \
  --pids-limit 256 --log-opt max-size=10m --log-opt max-file=3 \
  -v "$dir:$dir" synophoto-cuda:2 --gid "$gid" --device "$device" \
  --cache-size "$cache" --gpu-memory-mib "$memory"
i=0
while [ "$i" -lt 120 ]; do
  if [ -S "$dir/worker.sock" ] && [ "$(docker inspect -f '{{.State.Running}}' synophoto-cuda)" = true ]; then
    if docker exec synophoto-cuda python3 -c 'import socket; s=socket.socket(socket.AF_UNIX); s.settimeout(2); s.connect("/var/lib/synophoto-cuda/run/worker.sock"); s.close()' >/dev/null 2>&1; then
      echo "CUDA worker ready"
      exit 0
    fi
  fi
  sleep 1
  i=$((i + 1))
done
docker logs --tail 100 synophoto-cuda >&2
docker rm -f synophoto-cuda >/dev/null 2>&1 || true
echo "CUDA worker did not become ready" >&2
exit 1
