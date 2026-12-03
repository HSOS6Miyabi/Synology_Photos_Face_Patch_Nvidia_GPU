#!/bin/sh
set -eu
cd "$(dirname "$0")"
if [ "$(id -u)" -ne 0 ]; then echo "Run as root" >&2; exit 1; fi
if [ "$#" -lt 1 ] || [ "$#" -gt 2 ]; then echo "Usage: sh start-worker.sh PHOTOS_SERVICE_ACCOUNT [CUDA_DEVICE]" >&2; exit 1; fi
gid=$(id -g "$1")
device=0
if [ "$#" -eq 2 ]; then device=$2; fi
case "$device" in ''|*[!0-9]*) echo "Invalid GPU index" >&2; exit 1;; esac
dir=/var/run/synophoto-cuda
install -d -m 0770 -o root -g "$gid" "$dir"
docker build -t synophoto-cuda:1 .
if docker container inspect synophoto-cuda >/dev/null 2>&1; then docker rm -f synophoto-cuda; fi
rm -f "$dir/worker.sock"
docker run -d --restart unless-stopped --name synophoto-cuda --gpus all \
  --network none --security-opt no-new-privileges --cap-drop ALL --cap-add CHOWN \
  -v "$dir:$dir" synophoto-cuda:1 --gid "$gid" --device "$device"
i=0
while [ "$i" -lt 120 ]; do
  if [ -S "$dir/worker.sock" ] && [ "$(docker inspect -f '{{.State.Running}}' synophoto-cuda)" = true ]; then
    echo "CUDA worker socket ready"
    exit 0
  fi
  sleep 1
  i=$((i + 1))
done
docker logs --tail 100 synophoto-cuda >&2
echo "CUDA worker did not become ready" >&2
exit 1
