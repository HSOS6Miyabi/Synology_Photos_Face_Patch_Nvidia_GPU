# Architecture and validation

The release build uses the x86-64 Photos 1.9.1-10928 package, which contains the customized Inference Engine build custom_master_878892e33b28084ac710b9a2d8405df938bf978b, OpenVINO IR v10 models and Intel GPU/CPU plugins. The native plugin uses the legacy OpenVINO 2021.4 plugin interfaces. The installer checks whether the local Photos engine and models can run with this plugin.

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

The release manifest identifies the reference package by the SHA-256 digests and paths of its inference libraries and model files. Both matching and unfamiliar packages go through the same functional tests. The installer discovers CPU-path OpenVINO networks under `models/`, validates the paired weights and resolves the supported symbols from the package’s x86-64 shared libraries.

During `check` and `install`, the installer stages the patched libraries, their aliases and a temporary plugin registry. A child process loads the patched Photos libraries, checks the platform predicates and verifies that the model library’s dispatch relocation resolves to the staged adapter. It calls that resolved function on an actual model and compares the result with the original CPU engine. The numerical checks exercise each discovered model. The installer compares fingerprints again before modifying package files and preserves the original service state.

The package compatibility workflow runs the host-side unit tests and package validation with CPython 3.8.15, using only the standard library on the host side. The inference worker runs in a separate Python 3.11 test environment. It builds one plugin against Photos 1.9.1-10928 and runs it on several original x86-64 packages, including 1.7.1-10015 with its older model directory layout. The hosted runner loads the required DSM shared libraries from the official DS918+ image and runs the inference worker in CPU test mode. The installation tests exercise real package files with simulated DSM service control.

The release workflow also runs the patched fixture using the official DSM 7.2-72806 Apollolake x86-64 toolchain's dynamic loader and shared C/C++ runtime libraries, downloaded with a pinned checksum. This tests runtime ABI compatibility on Linux; the NAS kernel and service lifecycle still require DSM testing.

The release manifest records the immutable Docker Hub image digest and exact local image ID of the Linux amd64 CUDA worker. Deployment reuses the matching local image or pulls the digest from Docker Hub, then validates its identity and platform before starting the container. The release workflow tests the worker, pushes the image and verifies an anonymous digest pull after removing the local image. An exported image can be imported for offline installation. Hardware validation uses the selected Release's native plugin and image rather than rebuilding them.
