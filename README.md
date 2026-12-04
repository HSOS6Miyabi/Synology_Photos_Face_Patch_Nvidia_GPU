# Synology Photos NVIDIA GPU Patch

A native compatibility plugin and local CUDA inference service for Synology Photos on x86-64 DSM. The plugin retains Synology's original facial detection, feature extraction and object recognition models and database. It uses ONNX Runtime CUDA in an isolated container, without replacing DSM's legacy Inference Engine or installing modern CUDA libraries into the Photos process.

## Requirements

- DSM 7.2 or newer, x86-64 and Synology Photos 1.9.1-10928. The release includes a compatibility manifest containing hashes of the original tested libraries and models. Install and check reject modified or unverified package files.
- A working NVIDIA driver for the DSM kernel and NVIDIA Container Toolkit (Docker GPU access), and a Docker version supporting the --gpus and --pull options. The driver and container toolkit must already be installed for offline deployment.
- A CUDA 12-compatible GPU and driver, sufficient VRAM, Python 3.8+ and root access.
- A backup of the Photos configuration and database.

## Installation

Download the compiled patch archive, image-manifest.json, SHA256SUMS and every synophoto-cuda-image.tar.gz.part-* asset from the same Release. Verify the files using SHA256SUMS, then extract the patch archive in a root-controlled directory. Place the image parts in that directory (or specify --image-dir). Example, after downloading all release assets to one directory:

```sh
sha256sum -c SHA256SUMS
mkdir -p /opt/synophoto-cuda
tar -xzf synology-photos-cuda-x86_64.tar.gz -C /opt/synophoto-cuda
cd /opt/synophoto-cuda
```

For this example, pass --image-dir with the absolute path to the original download directory on the first worker command, or copy the parts into /opt/synophoto-cuda. Ensure Docker's storage volume has sufficient free space for the extracted image. Uninstall any earlier patch using its original installer before installing this version. Identify the actual Photos worker account (commonly SynologyPhotos; inspect the service processes). Confirm Docker can use the GPU.

```sh
sudo sh backend/start-worker.sh SynologyPhotos 0
sudo python3 install.py check --service-user SynologyPhotos
sudo python3 install.py install --service-user SynologyPhotos
sudo python3 install.py status
```

The first command verifies and imports the bundled Docker image, checks actual CUDA access, and starts a local inference container with the specified GPU index. It reuses the exact local image ID when already imported. Default deployment uses no network downloads or image builds. For source development only, specify --build to construct the image locally. Optional third and fourth arguments configure the number of cached sessions (default 6) and the CUDA allocator memory limit per session in MiB (default 512). The allocator limit does not include all CUDA runtime allocations. For GPUs with limited VRAM, reduce the cache size. The second executes the original models on the CUDA worker under the service account and compares their outputs against the original FP32 CPU engine before any package files are modified. Installation backs up original libraries and registry, preserves symlinks, permissions and the initial running/stopped state of Photos, and uses the DSM package manager to control the service. No external server receives photos or model tensors. The container has no network access.

Use `docker logs synophoto-cuda` and `nvidia-smi` to verify actual inference activity. If the worker is temporarily unavailable, a compatible loaded model uses the original CPU engine and periodically retries the worker. Unsupported models use the original CPU engine. The worker peer must be root-owned outside CPU test mode. System logs identify CPU fallback. The deployment script retains the previous container until the replacement is ready and restores it if the replacement fails. Interrupted worker replacements are recovered automatically on the next deployment, including the case where a replacement fails before returning a container ID. To recover separately, run `sudo sh backend/start-worker.sh --recover`. The worker uses a persistent host socket directory and can be restarted without replacing the patched libraries. Model sessions are cached by content, active sessions cannot be evicted, and connections are closed after each request. Unsupported buffer layouts or inference errors are handled by the original CPU engine.

## Uninstall

```sh
sudo python3 install.py uninstall
sudo docker rm -f synophoto-cuda
```

Uninstall before upgrading Photos. The installer verifies checksums and refuses to overwrite files modified by a package upgrade. It stores originals under /var/lib/synophoto-cuda/backup. If installation or restoration was interrupted, run `sudo python3 install.py recover` to restore the originals after verifying all recorded checksums.

## Development

See [technical design and validation](docs/cuda-plugin.md). CI builds the native adapter and backend, tests symbol rewriting and compares the actual Photos models against the original Inference Engine. CPU-mode integration tests exercise the same ONNX graph translation, plugin, tensor transport and request processing as the CUDA worker. The manually triggered NVIDIA hardware validation workflow requires a self-hosted Linux x86-64 runner labeled `nvidia` with Docker GPU access and tests the selected published release directly. DSM service integration and physical GPU validation are tracked separately.

Based on [jinlife/Synology_Photos_Face_Patch](https://github.com/jinlife/Synology_Photos_Face_Patch). GPL-3.0-only.

See [third-party software notices](THIRD_PARTY.md) for the terms applicable to the bundled CUDA image.
