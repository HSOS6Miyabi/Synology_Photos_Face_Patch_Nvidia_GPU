# Synology Photos NVIDIA GPU Patch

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
mkdir -p /opt/synophoto-cuda
tar -xzf synology-photos-cuda-x86_64.tar.gz -C /opt/synophoto-cuda
cd /opt/synophoto-cuda
```

The CUDA worker is published as a public Linux amd64 Docker Hub image. The installer retrieves the exact image by its immutable registry digest and verifies its local image ID against the release manifest. Ensure the Docker storage volume has sufficient free space. Uninstall any earlier patch using its original installer before installing this version. Identify the actual Photos worker account (commonly SynologyPhotos; inspect the service processes). Confirm Docker can use the GPU.

```sh
sudo sh backend/start-worker.sh SynologyPhotos 0
sudo python3 install.py check --service-user SynologyPhotos
sudo python3 install.py install --service-user SynologyPhotos
sudo python3 install.py status
```

The launcher accepts either `python3` or `python`. If your DSM exposes Python 3.8.15 as `python`, use `sudo "$(command -v python)" install.py ...` in place of `sudo python3 install.py ...` throughout this guide. To select the same interpreter explicitly for the deployment script, run `sudo env SPCUDA_PYTHON="$(command -v python)" sh backend/start-worker.sh SynologyPhotos 0`.

The first command pulls the matching Docker Hub image if it is missing locally, checks actual CUDA access, and starts a local inference container with the specified GPU index. It reuses the exact local image ID when already available. For source development only, specify --build to construct the image locally. Optional third and fourth arguments configure the number of cached sessions (default 6) and the CUDA allocator memory limit per session in MiB (default 512). The allocator limit does not include all CUDA runtime allocations. For GPUs with limited VRAM, reduce the cache size. The second executes the original models on the CUDA worker under the service account and compares their outputs against the original FP32 CPU engine before any package files are modified. Installation backs up original libraries and registry, preserves symlinks, permissions and the initial running/stopped state of Photos, and uses the DSM package manager to control the service. No external server receives photos or model tensors. The container has no network access.

Use `docker logs synophoto-cuda` and `nvidia-smi` to verify actual inference activity. If the worker is temporarily unavailable, a compatible loaded model uses the original CPU engine and periodically retries the worker. Unsupported models use the original CPU engine. The worker peer must be root-owned outside CPU test mode. System logs identify CPU fallback. The deployment script retains the previous container until the replacement is ready and restores it if the replacement fails. Interrupted worker replacements are recovered automatically on the next deployment, including the case where a replacement fails before returning a container ID. To recover separately, run `sudo sh backend/start-worker.sh --recover`. The worker uses a persistent host socket directory and can be restarted without replacing the patched libraries. Model sessions are cached by content, active sessions cannot be evicted, and connections are closed after each request. Unsupported buffer layouts or inference errors are handled by the original CPU engine.

## Photos updates

Uninstall the patch before updating Photos. After the update, start the matching CUDA worker and run the same `check` and `install` commands. Both commands locate supported library symbols by name, discover the installed OpenVINO models and test the patched libraries in a separate process under the Photos service account.

An incompatible inference interface, missing model weights or a failed numerical comparison stops installation before the installer changes any Photos files. An update that replaces the inference engine or changes its binary interface may need a new patch release.

## Offline installation

On a connected Linux amd64 Docker host, use the manifest from the selected Release to obtain and export the worker:

```sh
reference=$(python3 -c 'import json; print(json.load(open("image-manifest.json"))["reference"])')
docker pull --platform linux/amd64 "$reference"
image_id=$(docker image inspect -f '{{.Id}}' "$reference")
docker save -o synophoto-cuda.tar "$image_id"
```

Transfer the exported image and the verified patch archive to the NAS, import the image with `sudo docker load -i synophoto-cuda.tar`, and use `sudo sh backend/start-worker.sh SynologyPhotos 0 --offline` from the extracted patch directory. The same release image ID is required. No registry credentials or network access are needed on the NAS when the image is already installed.

## Uninstall

```sh
sudo python3 install.py uninstall
sudo docker rm -f synophoto-cuda
```

The installer verifies checksums before it restores the original files. It stores originals under /var/lib/synophoto-cuda/backup. If installation or restoration was interrupted, run `sudo python3 install.py recover` to restore the originals after verifying all recorded checksums.

## Development

See [technical design and validation](docs/cuda-plugin.md). The release workflow publishes the tested worker to the Docker Hub repository `<DOCKER_USERNAME>/synophoto-cuda` using the repository secrets `DOCKER_USERNAME` and `DOCKER_PASSWORD` (a Docker Hub access token with write permission is recommended). The repository must be public; CI verifies that the digest can be pulled without credentials. CI builds the native adapter and backend, tests symbol rewriting and compares the actual Photos models against the original Inference Engine. CPU-mode integration tests exercise the same ONNX graph translation, plugin, tensor transport and request processing as the CUDA worker. The manually triggered NVIDIA hardware validation workflow requires a self-hosted Linux x86-64 runner labeled `nvidia` with Docker GPU access and tests the selected published release directly. DSM service integration and physical GPU validation are tracked separately.

Based on [jinlife/Synology_Photos_Face_Patch](https://github.com/jinlife/Synology_Photos_Face_Patch). GPL-3.0-only.

See [third-party software notices](THIRD_PARTY.md) for the terms applicable to the bundled CUDA image.
