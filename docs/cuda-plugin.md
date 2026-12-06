# Architecture and validation

The target Photos 1.9.1-10928 package (DSM 7.2 or newer, x86-64) contains the customized Inference Engine build custom_master_878892e33b28084ac710b9a2d8405df938bf978b, OpenVINO IR v10 models and Intel GPU/CPU plugins. The native plugin uses the legacy 2021.4 plugin interfaces; it does not load a current OpenVINO C++ library into Photos.

## Inference path

1. The ELF adapter selects the original OpenVINO network family and redirects LoadNetwork to CUDA. The original CPU plugin stays registered.
2. The compatibility plugin serializes the network after Photos reshapes it, preserving input and output names and sizes.
3. The local inference worker converts the static IR graph to ONNX, including group convolution, PReLU, pooling, reshape, transpose, splits, concatenation, matrix multiplication and reductions. FP16 weights and computation are promoted to FP32.
4. ONNX Runtime executes the model with CUDAExecutionProvider; a profiling check confirms the neural-network compute operators execute on CUDA. Tensor data travels through a private Unix socket with a versioned frame protocol, bounded tensor sizes and exact input/output descriptor validation. A content-addressed LRU session cache avoids repeated model compilation and retains no idle client connections.
5. Unsupported networks or failed requests use the original CPU implementation and log the fallback. A compatible network loaded while the worker is offline retries the worker without requiring a Photos restart.

The inference container uses CUDA 12 and cuDNN 9. It requires a DSM-compatible NVIDIA driver and NVIDIA Container Toolkit. It contains no Synology binaries. GPU selection is configured when starting the worker.

## Verification

The release binaries are built with GCC 12 and glibc 2.36. The CI release workflow extracts the official SPK temporarily, compiles the plugin against the bundled runtime, verifies ABI compatibility, tests the dispatch adapter, and compares the model outputs from both inference engines. The tests also exercise resized inputs, batched inputs, asynchronous requests, CPU recovery after a worker disconnect, caller-provided input/output buffers and layout conversion, malformed frames, concurrent clients, cache eviction, and restoration of actual package files after an interrupted installation. CI also builds the CUDA deployment image and runs its CPU mode. The models are not redistributed.

Hardware testing requires a DSM-compatible NVIDIA driver and a GPU. The worker refuses to report CUDA readiness unless compute operators run on the CUDA provider. CPU-only integration tests do not qualify as hardware validation.

The release contains a generated compatibility manifest for the exact official Photos libraries and five original models. The installer validates this manifest before and after stopping the package and tests dynamic loading of both release libraries before modification. The transaction preserves whether Photos was running. CI exercises dynamic relocation through a patched test DSO linked against the original Inference Engine.

The release workflow also runs the patched fixture using the official DSM 7.2-72806 Apollolake x86-64 toolchain's dynamic loader and shared C/C++ runtime libraries, downloaded with a pinned checksum. This tests runtime ABI compatibility on Linux; the NAS kernel and service lifecycle still require DSM testing.

The release manifest records the immutable Docker Hub image digest and exact local image ID of the Linux amd64 CUDA worker. Deployment reuses the matching local image or pulls the digest from Docker Hub, then validates its identity and platform before starting the container. The release workflow tests the worker, pushes the image and verifies an anonymous digest pull after removing the local image. An exported image can be imported for offline installation. Hardware validation uses the selected Release's native plugin and image rather than rebuilding them.
