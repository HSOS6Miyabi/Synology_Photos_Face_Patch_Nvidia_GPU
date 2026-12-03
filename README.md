# Synology Photos NVIDIA GPU Patch

A native compatibility plugin and local CUDA inference service for Synology Photos on x86-64 DSM. The plugin retains Synology's original facial detection, feature extraction and object recognition models and database. It uses ONNX Runtime CUDA in an isolated container, without replacing DSM's legacy Inference Engine or installing modern CUDA libraries into the Photos process.

## Requirements

- DSM 7.2 or newer, x86-64 and Synology Photos 1.9.1-10928. Other package versions need ABI and model validation.
- A working NVIDIA driver for the DSM kernel and NVIDIA Container Toolkit (Docker GPU access).
- A CUDA 12-compatible GPU and driver, sufficient VRAM, Python 3.8+ and root access.
- A backup of the Photos configuration and database.

## Installation

Download and extract the release in a directory accessible to the Photos service account, with all files owned by root. Identify the actual Photos worker account (commonly SynologyPhotos; inspect the service processes). Confirm Docker can use the GPU.

```sh
sudo sh backend/start-worker.sh SynologyPhotos 0
sudo python3 install.py check --service-user SynologyPhotos
sudo python3 install.py install --service-user SynologyPhotos
sudo python3 install.py status
```

The first command starts a local inference container with the specified GPU index. The second executes the original models on the CUDA worker under the service account and compares their outputs against the original FP32 CPU engine before any package files are modified. Installation backs up original libraries and registry, preserves symlinks and file permissions, and restarts Photos. No external server receives photos or model tensors. The container has no network access.

Use `docker logs synophoto-cuda` and `nvidia-smi` to verify actual inference activity. If the worker cannot load a model, the adapter returns to the original CPU engine; if a request fails during inference, it retries via the CPU plugin. System logs identify CPU fallback. The service worker can be restarted without replacing the patched libraries.

## Uninstall

```sh
sudo python3 install.py uninstall
sudo docker rm -f synophoto-cuda
```

Uninstall before upgrading Photos. The installer verifies checksums and refuses to overwrite files that were modified by a package upgrade.

## Development

See [technical design and validation](docs/cuda-plugin.md). CI builds the native adapter and backend, tests symbol rewriting and compares the actual Photos models against the original Inference Engine. CPU-mode integration tests exercise the same ONNX graph translation, plugin, tensor transport and request processing as the CUDA worker. The manually triggered NVIDIA hardware validation workflow requires a self-hosted Linux x86-64 runner labeled `nvidia` with Docker GPU access. DSM service integration and physical GPU validation are tracked separately.

Based on [jinlife/Synology_Photos_Face_Patch](https://github.com/jinlife/Synology_Photos_Face_Patch). GPL-3.0-only.
