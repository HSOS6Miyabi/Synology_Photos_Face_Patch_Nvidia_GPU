# Synology Photos NVIDIA GPU Patch

Experimental x86-64 CUDA inference adapter for Synology Photos. Based on the platform patch mechanism of [jinlife/Synology_Photos_Face_Patch](https://github.com/jinlife/Synology_Photos_Face_Patch). The Photos database, original neural network models and application interface remain unchanged.

The patch selects the OpenVINO model family and redirects the legacy Inference Engine `Core::LoadNetwork` call to the CUDA device. The Intel GPU selection logic is bypassed; the original CPU plugin remains registered for model-load failures. The adapter records successful CUDA loads and CPU fallback in syslog. It preserves symlinks and verifies original and modified file checksums.

## Requirements

- x86-64 DSM 7, Synology Photos with the legacy Inference Engine ABI (target: 1.9.1-10928).
- NVIDIA Linux kernel driver compatible with the running DSM kernel, and CUDA device access for the Photos service account.
- A **legacy OpenVINO CUDA plugin built for the exact Inference Engine ABI supplied by Photos** and its compatible CUDA, cuDNN and cuTENSOR runtime libraries. The modern OpenVINO NVIDIA plugin cannot be substituted for a legacy plugin.
- Python 3.8+ and root access for installation.
- Back up Photos configuration and database before modifying the package.

The release contains the compiled adapter and installer, not the proprietary DSM package or NVIDIA runtime. See [CUDA plugin build](docs/cuda-plugin.md).

## Installation

Extract the release archive to a root-controlled directory. Install the compatible CUDA plugin and its dependencies; make sure the dependency libraries can be resolved by the DSM service process.

```sh
sudo python3 install.py check --plugin /path/to/libCUDAPlugin.so
sudo python3 install.py install --plugin /path/to/libCUDAPlugin.so
sudo python3 install.py status
```

Use `--service-user SynologyPhotos` if this account exists and is the worker identity. Its environment must resolve the same CUDA libraries. The preflight executes the original model files on CUDA before the service is stopped. If a required model, driver or library is incompatible, installation fails. The installer keeps originals under `/var/packages/SynologyPhotos/var/nvidia-patch`.

After importing photos, inspect system logs for `SynologyPhotos CUDA: network loaded on CUDA` and monitor the worker with `nvidia-smi`. A model that fails to compile on CUDA is retried on CPU and logged. Runtime inference errors after successful compilation are handled by Photos.

```sh
sudo python3 install.py uninstall
```

Uninstall before upgrading Photos. The installer refuses to restore files whose checksums have changed since installation.

## Development and verification

```sh
make
make test
```

CI builds the adapter, verifies ABI redirection and fallback against a mock Inference Engine, inspects the official x86-64 package, and publishes an experimental release. DSM plus NVIDIA hardware testing is required before declaring production compatibility.

GPL-3.0-only. See LICENSE.
