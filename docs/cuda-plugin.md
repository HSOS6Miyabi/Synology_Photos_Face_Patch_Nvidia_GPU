# CUDA backend

The Photos 1.9.1-10928 x86-64 package contains `libinference_engine.so`, `libinference_engine_c_api.so`, `libngraph.so` and IR v10 models. This is the legacy API generation. Do not replace the bundled Inference Engine or nGraph libraries with current OpenVINO releases.

The historical [OpenVINO contrib CUDA plugin](https://github.com/openvinotoolkit/openvino_contrib/tree/e3e09b77fa1e065baccd3f9f31eddf6a0a5f94d5/modules/cuda_plugin) is a candidate backend for the 2021.4 Inference Engine generation. Match the installed engine's exact version and C++ ABI before deploying it; the plugin must be built for the target GPU architectures and a glibc no newer than DSM's. The plugin has dependencies on CUDA 11.2, cuDNN 8.1 and cuTENSOR 1.3 in its historical build instructions.

When using that source revision:

```sh
git clone --recursive --branch 2021.4 https://github.com/openvinotoolkit/openvino.git
git clone https://github.com/openvinotoolkit/openvino_contrib.git
git -C openvino_contrib checkout e3e09b77fa1e065baccd3f9f31eddf6a0a5f94d5
git -C openvino_contrib submodule update --init --recursive
cmake -S openvino -B openvino-build -DCMAKE_BUILD_TYPE=Release -DENABLE_TESTS=OFF -DENABLE_PYTHON=OFF
cmake --build openvino-build -j "$(nproc)"
cmake -S openvino_contrib/modules/cuda_plugin -B cuda-build -DCMAKE_BUILD_TYPE=Release -DInferenceEngineDeveloperPackage_DIR="$(pwd)/openvino-build" -DENABLE_TESTS=OFF
cmake --build cuda-build --target CUDAPlugin -j "$(nproc)"
find openvino cuda-build -name libCUDAPlugin.so
```

Build on a compatible Linux toolchain with the required NVIDIA development libraries installed; see the upstream README. The resulting plugin must pass the installer's actual model inference check on the NAS. The legacy backend's supported GPU architectures, operations and precision are limited by its CUDA library and upstream implementation. A newer plugin or driver alone does not establish compatibility.

No third-party proprietary binaries are redistributed by this repository.
