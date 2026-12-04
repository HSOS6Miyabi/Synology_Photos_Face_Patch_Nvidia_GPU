# Third-party software

The Synology Photos CUDA patch source is licensed under GPL-3.0-only. The prebuilt worker image contains separately licensed third-party software, including the NVIDIA CUDA and cuDNN runtime, Ubuntu packages, ONNX Runtime and its Python dependencies. Those components retain their respective licenses. Use and distribution of the NVIDIA components are subject to the applicable NVIDIA license terms, including the [NVIDIA Deep Learning Container License](https://developer.download.nvidia.com/licenses/NVIDIA_Deep_Learning_Container_License.pdf) and [CUDA Toolkit EULA](https://docs.nvidia.com/cuda/eula/index.html). The image retains the upstream NVIDIA notices and package copyright files.

This software contains source code provided by NVIDIA Corporation.

Upstream source and license references:

- [NVIDIA CUDA container source](https://gitlab.com/nvidia/container-images/cuda)
- [NVIDIA CUDA open-source component archives](https://developer.download.nvidia.com/compute/cuda/opensource/)
- [Ubuntu source packages](https://archive.ubuntu.com/ubuntu/pool/)
- [ONNX Runtime](https://github.com/microsoft/onnxruntime)
- [ONNX](https://github.com/onnx/onnx)
- [NumPy](https://github.com/numpy/numpy)

The worker's Dockerfile and dependency specification are included in the patch archive. Synology's proprietary package libraries and neural network models are obtained from the locally installed Synology Photos package and are not included in the distributed image.
