# Synology Photos NVIDIA GPU Patch

[简体中文](README.zh-CN.md)

A native compatibility plugin and local CUDA inference service for Synology Photos on x86-64 DSM. The plugin retains Synology's original facial detection, feature extraction and object recognition models and database. It uses ONNX Runtime CUDA in an isolated container, without replacing DSM's legacy Inference Engine or installing modern CUDA libraries into the Photos process.

## Requirements

- DSM 7.2 or newer on x86-64, with Synology Photos using the legacy OpenVINO Inference Engine. The installer tests the libraries and recognition models in your installed package. Compatible Photos updates can use the same patch release.
- A working NVIDIA driver for the DSM kernel and NVIDIA Container Toolkit (Docker GPU access), and a Docker version supporting the --gpus and --pull options. The driver and container toolkit must already be installed.
- A CUDA 12-compatible GPU and driver, sufficient VRAM and root access. The DSM host needs only Python 3.8 or newer (including the DSM-provided Python 3.8.15) and its standard library. The Docker image supplies its own Python and inference dependencies; no pip packages or Python upgrade are needed on DSM.
- A backup of the Photos configuration and database.

## Installation

Download the compiled patch archive, image-manifest.json and SHA256SUMS from the same Release. Verify and extract the archive in a root-controlled directory.

```sh
sha256sum -c SHA256SUMS
sudo install -d -m 0755 -o root -g root /opt/synophoto-cuda
sudo tar --no-same-owner -xzf synology-photos-cuda-x86_64.tar.gz -C /opt/synophoto-cuda
sudo chmod -R go-w /opt/synophoto-cuda
cd /opt/synophoto-cuda
```

The CUDA worker is published as the public Linux amd64 Docker Hub image [`kenvix/synophoto-cuda:latest`](https://hub.docker.com/r/kenvix/synophoto-cuda). The installer retrieves the exact image by its immutable registry digest and verifies its local image ID against the release manifest. Ensure the Docker storage volume has sufficient free space. Uninstall any earlier patch using its original installer before installing this version. Identify the actual Photos worker account (commonly SynologyPhotos; inspect the service processes). Confirm Docker can use the GPU.

```sh
sudo sh backend/start-worker.sh SynologyPhotos 0
sudo python3 install.py check --service-user SynologyPhotos
sudo python3 install.py install --service-user SynologyPhotos
sudo python3 install.py status
```

The launcher accepts either `python3` or `python`. If your DSM exposes Python 3.8.15 as `python`, use `sudo "$(command -v python)" install.py ...` in place of `sudo python3 install.py ...` throughout this guide. To select the same interpreter explicitly for the deployment script, run `sudo env SPCUDA_PYTHON="$(command -v python)" sh backend/start-worker.sh SynologyPhotos 0`.

The first command pulls the matching Docker Hub image if it is missing locally, checks actual CUDA access, and starts a local inference container with the specified GPU index. It reuses the exact local image ID when already available. For source development only, specify --build to construct the image locally. Optional third and fourth arguments configure the number of cached sessions (default 6) and the CUDA allocator memory limit per session in MiB (default 512). The allocator limit does not include all CUDA runtime allocations. For GPUs with limited VRAM, reduce the cache size. The second executes the original models on the CUDA worker under the service account and compares their outputs against the original FP32 CPU engine before any package files are modified. Installation backs up original libraries and registry, preserves symlinks, permissions and the initial running/stopped state of Photos, and uses the DSM package manager to control the service. No external server receives photos or model tensors. The container has no network access.

Use `docker logs synophoto-cuda` and `nvidia-smi` to verify actual inference activity. If the worker is temporarily unavailable, a compatible loaded model uses the original CPU engine and periodically retries the worker. Unsupported models use the original CPU engine. The worker peer must be root-owned outside CPU test mode. System logs identify CPU fallback. The deployment script retains the previous container until the replacement is ready and restores it if the replacement fails. Interrupted worker replacements are recovered automatically on the next deployment, including the case where a replacement fails before returning a container ID. To recover separately, run `sudo sh backend/start-worker.sh --recover`. The worker uses a persistent host socket directory and can be restarted without replacing the patched libraries. Model sessions are cached by content, active sessions cannot be evicted, and connections are closed after each request. Unsupported buffer layouts or inference errors are handled by the original CPU engine.

## Container Manager (Docker Compose)

You can manage the CUDA worker from DSM's native Container Manager instead of using the automatic deployment script. The native Photos patch is still installed on DSM with `install.py`. Both deployment methods use the same Unix socket and inference protocol.

### Prepare DSM and verify GPU access

Install Container Manager and a working NVIDIA driver and NVIDIA Container Toolkit compatible with your DSM kernel and Docker daemon. Container Manager itself does not supply NVIDIA GPU support. The GPU must support the CUDA 12 runtime. Enable SSH temporarily if you need a terminal. Use a root-controlled directory for the extracted files from the selected [Release](https://github.com/HSOS6Miyabi/Synology_Photos_Face_Patch_Nvidia_GPU/releases), as described above.

The default Docker Hub image is [`kenvix/synophoto-cuda:latest`](https://hub.docker.com/r/kenvix/synophoto-cuda). It tracks the newest published release. Verify that the locally downloaded image matches the manifest from your patch archive before using it:

```sh
cd /opt/synophoto-cuda
PYTHON=$(command -v python3 || command -v python)
"$PYTHON" --version
sudo nvidia-smi
sudo docker pull --platform linux/amd64 kenvix/synophoto-cuda:latest
expected=$("$PYTHON" -c 'import json; print(json.load(open("image-manifest.json"))["image_id"])')
sudo docker image inspect -f '{{.Id}}' kenvix/synophoto-cuda:latest
printf 'Expected image ID: %s\n' "$expected"
sudo docker run --rm --gpus all --network none \
  kenvix/synophoto-cuda:latest --device 0 --check-only
```

Continue only when the displayed image ID equals the expected ID and the CUDA check succeeds. If the IDs differ, download the corresponding release and verify its checksums, or use the exact digest from the installed release's manifest in place of the latest tag. Never mix the worker image and native plugin from different releases without verification.

### Create a project

1. Identify the Photos inference service account (usually `SynologyPhotos`; check the actual worker processes). Run the following commands once, with no existing worker using this socket. If switching from the automatic deployment script, complete any interrupted deployment with its recovery command and stop/remove its worker container first. Do not run both deployment methods at once.

   ```sh
   PHOTOS_USER=SynologyPhotos
   PHOTOS_GID=$(id -g "$PHOTOS_USER")
   printf 'Photos GID: %s\n' "$PHOTOS_GID"
   sudo install -d -m 0755 -o root -g root /var/lib/synophoto-cuda
   sudo install -d -m 0750 -o root -g "$PHOTOS_GID" /var/lib/synophoto-cuda/run
   ```

2. Open **Container Manager → Project → Create**. Set the project name to `synophoto-cuda` and choose a working directory, for example `/volume1/docker/synophoto-cuda` (create it first). Save the following line in the project's `.env` file, substituting the GID printed above:

   ```dotenv
   PHOTOS_GID=12345
   ```

   Alternatively, replace the entire `${PHOTOS_GID:?Set PHOTOS_GID in .env}` expression in the YAML below with the actual numeric GID, keeping the quotation marks. This avoids dependence on environment-file handling in different Container Manager versions.

3. Import [compose.yaml](docs/compose.yaml) or paste the following into the YAML editor. Do not enable a Web Station portal or publish ports. The container uses a private host Unix socket and needs no network access.

   ```yaml
   services:
     synophoto-cuda:
       image: kenvix/synophoto-cuda:latest
       container_name: synophoto-cuda
       restart: unless-stopped
       pull_policy: never
       user: "0:0"
       network_mode: none
       security_opt:
         - no-new-privileges:true
       cap_drop: [ALL]
       cap_add: [CHOWN]
       pids_limit: 256
       volumes:
         - /var/lib/synophoto-cuda/run:/var/lib/synophoto-cuda/run
       command:
         - --socket
         - /var/lib/synophoto-cuda/run/worker.sock
         - --gid
         - "${PHOTOS_GID:?Set PHOTOS_GID in .env}"
         - --device
         - "0"
         - --cache-size
         - "6"
         - --gpu-memory-mib
         - "512"
       deploy:
         resources:
           reservations:
             devices:
               - driver: nvidia
                 count: all
                 capabilities: [gpu]
       logging:
         driver: json-file
         options:
           max-size: "10m"
           max-file: "3"
   ```

4. Finish the project wizard and start the project. GPU access uses Compose device reservations, which work with Docker/Compose versions supporting NVIDIA device requests. If the DSM Compose version does not understand `pull_policy`, remove that field after pulling the image and compare the running container's image ID before installing the patch. If the NVIDIA device reservation is unsupported, use a compatible Container Manager/Compose version or the automatic deployment script; assigning only `/dev/nvidia*` devices without the matching driver libraries is insufficient.

5. Confirm the running worker uses the matching image and that its socket is accessible by the Photos account:

   ```sh
   sudo docker inspect -f '{{.Image}}' synophoto-cuda
   sudo docker logs --tail 100 synophoto-cuda
   sudo -u "$PHOTOS_USER" test -S /var/lib/synophoto-cuda/run/worker.sock
   ```

   The first command must display the same image ID as the release manifest. Look for a message indicating `CUDAExecutionProvider` is listening. The worker must run as root and create its socket with group ownership matching the Photos service account; do not use privileged mode or world-writable socket permissions.

### Apply and manage the native patch

From the extracted release directory, run:

```sh
cd /opt/synophoto-cuda
sudo "$PYTHON" install.py check --service-user "$PHOTOS_USER"
sudo "$PYTHON" install.py install --service-user "$PHOTOS_USER"
sudo "$PYTHON" install.py status
```

The check exercises the installed Photos models against the CUDA worker before any package files are replaced. Open Photos and let it index new images. Use `sudo nvidia-smi`, Container Manager logs and DSM system logs to confirm inference activity.

Use Container Manager to stop, start, or restart the worker. To update the patch and worker, uninstall the old patch first, stop the project, download and verify the matching new release, pull `kenvix/synophoto-cuda:latest`, rebuild/recreate the project, verify its running image ID, and run the new patch's check and install. Do not use an automatic image updater independently of the native patch.

To remove this setup, run `sudo "$PYTHON" install.py uninstall` before stopping and deleting the project in Container Manager. Keep the patch's backup directory until the uninstall succeeds. For a CUDA initialization error, check the host NVIDIA driver and Container Toolkit; for socket permission errors, check the service account, GID and directory ownership; for a failed model or ABI check, keep the original Photos package unchanged and inspect the error.

References: [Synology Container Manager projects](https://kb.synology.com/en-global/DSM/help/ContainerManager/docker_project), [Docker Compose GPU configuration](https://docs.docker.com/compose/how-tos/gpu-support/).

## Photos updates

Uninstall the patch before updating Photos. After the update, start the matching CUDA worker and run the same `check` and `install` commands. Both commands locate supported library symbols by name, discover the installed OpenVINO models and test the patched libraries in a separate process under the Photos service account.

An incompatible inference interface, missing model weights or a failed numerical comparison stops installation before the installer changes any Photos files. An update that replaces the inference engine or changes its binary interface may need a new patch release.

## Offline installation

On a connected Linux amd64 Docker host, use the manifest from the selected Release to obtain and export the worker:

```sh
docker pull --platform linux/amd64 kenvix/synophoto-cuda:latest
image_id=$(docker image inspect -f '{{.Id}}' kenvix/synophoto-cuda:latest)
expected=$(python3 -c 'import json; print(json.load(open("image-manifest.json"))["image_id"])')
test "$image_id" = "$expected" || { echo 'Download the matching release or pull its exact digest'; exit 1; }
docker save -o synophoto-cuda.tar "$image_id"
```

Transfer the exported image and the verified patch archive to the NAS, import the image with `sudo docker load -i synophoto-cuda.tar`, and use `sudo sh backend/start-worker.sh SynologyPhotos 0 --offline` from the extracted patch directory. The same release image ID is required. If latest has advanced beyond your selected release, use its manifest's exact digest for offline export. No registry credentials or network access are needed on the NAS when the image is already installed.

## Uninstall

```sh
sudo python3 install.py uninstall
sudo docker rm -f synophoto-cuda
```

The installer verifies checksums before it restores the original files. It stores originals under /var/lib/synophoto-cuda/backup. If installation or restoration was interrupted, run `sudo python3 install.py recover` to restore the originals after verifying all recorded checksums.

## Development

See [technical design and validation](docs/cuda-plugin.md). The release workflow publishes the tested worker to the Docker Hub repository `kenvix/synophoto-cuda` and promotes the published manifest to `latest` using the repository secrets `DOCKER_USERNAME` and `DOCKER_PASSWORD` (a Docker Hub access token with write permission is recommended). The repository must be public; CI verifies that the digest can be pulled without credentials. CI builds the native adapter and backend, tests symbol rewriting and compares the actual Photos models against the original Inference Engine. CPU-mode integration tests exercise the same ONNX graph translation, plugin, tensor transport and request processing as the CUDA worker. The manually triggered NVIDIA hardware validation workflow requires a self-hosted Linux x86-64 runner labeled `nvidia` with Docker GPU access and tests the selected published release directly. DSM service integration and physical GPU validation are tracked separately.

Based on [jinlife/Synology_Photos_Face_Patch](https://github.com/jinlife/Synology_Photos_Face_Patch). GPL-3.0-only.

See [third-party software notices](THIRD_PARTY.md) for the terms applicable to the bundled CUDA image.

## Hyper-V GPU-PV / WSL driver sharing

For a DSM guest using `/dev/dxg`, select the explicit GPU-PV backend:

```sh
sh backend/start-worker.sh SynologyPhotos 0 --gpu-mode gpu-pv
```

The guest must already have working dxgkrnl support and matching host driver libraries at `/usr/lib/wsl/lib` and `/usr/lib/wsl/drivers`. This mode passes only `/dev/dxg` and read-only library binds to both the CUDA preflight and persistent worker. It does not require NVIDIA Container Toolkit, `/dev/nvidia*`, privileged containers, or `--gpus all`. Container CUDA/cuDNN dependencies still come from the verified worker image. Native mode remains the default. Do not use the native Compose GPU reservation example for GPU-PV. Restart/recreate the worker after host driver updates or changes to the shared library mounts.

When migrating from a CPU patch, preserve the installed patched files and symlinks first, and restore the matching vendor originals before running the new installer's compatibility check. A `.bak` is usable only if its provenance and Photos version are known; do not assume any file named `.bak` is original.

On DSM installations where `/tmp` is mounted `noexec`, use an executable temporary filesystem for `check`, `install` and `uninstall`, for example `TMPDIR=/volume2/@tmp python3 install.py check --service-user SynologyPhotos`. Substitute an existing volume's shared temporary directory; do not remove `noexec` from `/tmp`. Deployment preserves traversal access to the socket parent even under a restrictive root umask, while the socket remains group restricted.
