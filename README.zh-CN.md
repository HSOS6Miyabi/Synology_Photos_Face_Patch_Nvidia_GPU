# Synology Photos NVIDIA GPU 补丁

[English](README.md)

本项目适用于 x86-64 架构的 DSM，使用原生兼容插件和独立的 CUDA 推理容器为 Synology Photos 提供 NVIDIA GPU 加速。项目保留群晖自带的人脸检测、人脸特征提取、物体识别模型和照片数据库，通过 ONNX Runtime CUDA 执行推理，无需替换 DSM 自带的 OpenVINO 推理引擎，也无需在 Photos 进程中安装现代 CUDA 库。

## 系统要求

- DSM 7.2 或更新版本，x86-64 架构；Synology Photos 使用兼容的旧版 OpenVINO Inference Engine。安装器会自动检测已安装套件的动态链接库和 AI 模型。已通过 Photos 1.7.1-10015、1.8.2-10090、1.9.0-10924 和 1.9.1-10928 的自动化兼容性测试。
- 与 DSM 内核兼容的 NVIDIA 驱动，以及为 Container Manager 的 Docker 服务配置好的 NVIDIA Container Toolkit。Container Manager 本身不会安装 NVIDIA GPU 驱动。
- 支持 CUDA 12 的 NVIDIA 显卡及驱动、足够的显存，以及支持 `--gpus` 和 `--pull` 参数的 Docker 版本。
- DSM 自带的 Python 3.8 或更新版本（包括 Python 3.8.15）及 root 权限。宿主机无需安装任何第三方 Python 软件包，CUDA 容器包含独立的 Python 环境及推理依赖。
- 安装前备份 Photos 配置和数据库。

## 下载及安装

从同一个 [GitHub Release](https://github.com/HSOS6Miyabi/Synology_Photos_Face_Patch_Nvidia_GPU/releases) 下载 `synology-photos-cuda-x86_64.tar.gz`、`image-manifest.json` 和 `SHA256SUMS`。在下载目录中执行：

```sh
sha256sum -c SHA256SUMS
sudo install -d -m 0755 -o root -g root /opt/synophoto-cuda
sudo tar --no-same-owner -xzf synology-photos-cuda-x86_64.tar.gz -C /opt/synophoto-cuda
sudo chmod -R go-w /opt/synophoto-cuda
cd /opt/synophoto-cuda
PYTHON=$(command -v python3 || command -v python)
"$PYTHON" --version
PHOTOS_USER=SynologyPhotos
```

请确保安装目录由 root 管理，普通用户无法修改其中的程序。根据实际 Photos 推理进程的账户设置 `PHOTOS_USER`。如果已经安装过其他版本的补丁，请使用该版本的安装器先行卸载。

默认 Docker Hub 镜像为 [`kenvix/synophoto-cuda:latest`](https://hub.docker.com/r/kenvix/synophoto-cuda)，对应最近发布的版本。自动部署程序会根据 Release 中的清单下载并校验匹配的镜像。

### 方法一：自动部署

```sh
sudo env SPCUDA_PYTHON="$PYTHON" sh backend/start-worker.sh "$PHOTOS_USER" 0
sudo "$PYTHON" install.py check --service-user "$PHOTOS_USER"
sudo "$PYTHON" install.py install --service-user "$PHOTOS_USER"
sudo "$PYTHON" install.py status
```

启动脚本会检查 CUDA 是否正常工作，然后创建本地推理容器。第二个位置参数为容器内的 GPU 编号，默认为 0；第三、第四个参数分别为缓存的模型会话数量（默认 6）和每个会话的 CUDA 内存分配器限制（默认 512 MiB）。该限制不包含 CUDA 的全部显存开销。显存较小的显卡可以适当减少缓存数量。

安装程序会先验证模型库的二进制接口和函数重定向，再将每个模型的推理结果与原始 CPU 推理引擎进行比较。通过检查后才会修改 Photos 套件文件。原有符号链接、文件权限、扩展属性以及服务运行状态均予以保留。

## 方法二：使用 DSM 原生 Container Manager（Docker Compose）

可以通过 DSM 的 Container Manager 图形界面创建和管理 CUDA 容器。Photos 原生补丁仍通过宿主机的 `install.py` 安装。两种部署方式使用同一个 Unix 域套接字，不应同时运行。

### 1. 检查 NVIDIA GPU 和镜像

在套件中心安装 Container Manager，并确保 DSM 已安装与当前内核匹配的 NVIDIA 驱动和 NVIDIA Container Toolkit。必要时暂时启用 SSH，通过终端执行以下命令：

```sh
cd /opt/synophoto-cuda
PYTHON=$(command -v python3 || command -v python)
PHOTOS_USER=SynologyPhotos
sudo nvidia-smi
sudo docker pull --platform linux/amd64 kenvix/synophoto-cuda:latest
expected=$("$PYTHON" -c 'import json; print(json.load(open("image-manifest.json"))["image_id"])')
sudo docker image inspect -f '{{.Id}}' kenvix/synophoto-cuda:latest
printf 'Expected image ID: %s\n' "$expected"
sudo docker run --rm --gpus all --network none \
  kenvix/synophoto-cuda:latest --device 0 --check-only
```

确认显示的镜像 ID 与清单中的 ID 一致，并且 CUDA 检查成功，再继续安装。如果 ID 不同，请下载与当前镜像对应的 Release，或使用当前 Release 清单中的完整镜像摘要。补丁和容器应使用经过验证的对应版本。

### 2. 创建套接字目录

确认 Photos 实际的推理服务账户，通常为 `SynologyPhotos`。如果此前使用自动部署方式，请先完成可能中断的部署恢复，再停止并删除原来的推理容器。确认没有其他推理容器使用相同的套接字目录后，执行：

```sh
PHOTOS_USER=SynologyPhotos
PHOTOS_GID=$(id -g "$PHOTOS_USER")
printf 'Photos GID: %s\n' "$PHOTOS_GID"
sudo install -d -m 0755 -o root -g root /var/lib/synophoto-cuda
sudo install -d -m 0750 -o root -g "$PHOTOS_GID" /var/lib/synophoto-cuda/run
```

记下显示的 GID。容器通过该目录中的 `worker.sock` 与 Photos 交换张量和模型数据，目录不能对任意用户开放写入权限。

### 3. 在 Container Manager 中创建项目

1. 打开 **Container Manager → 项目 → 新增**。
2. 项目名称填写 `synophoto-cuda`。选择工作目录，例如事先创建的 `/volume1/docker/synophoto-cuda`。
3. 在工作目录中创建 `.env` 文件，填入上一步获得的实际 GID：

   ```dotenv
   PHOTOS_GID=12345
   ```

   也可以直接将下方 YAML 中的整个 `${PHOTOS_GID:?Set PHOTOS_GID in .env}` 表达式替换为实际 GID，并保留双引号。这样无需依赖不同版本 Container Manager 对 `.env` 文件的处理方式。

4. 导入 [compose.yaml](docs/compose.yaml)，或在创建向导的 YAML 编辑器中粘贴以下配置：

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

5. 完成创建向导并启动项目。无需配置 Web Station 门户、端口映射或网络连接。

上述配置使用 Compose 的 NVIDIA 设备请求机制，默认开放所有 GPU，在容器内通过 `--device 0` 选择第一张显卡。多显卡环境可以修改该编号，或将 `count: all` 改为 `device_ids: ["GPU-实际UUID"]`，只分配指定的 GPU（两项不能同时填写）。仅分配一张显卡时，容器内的设备编号通常为 0。

如果旧版 Compose 不支持 `pull_policy`，可以在手动拉取镜像后删除该字段，并在安装补丁前再次核对实际运行的镜像 ID。如果不支持 NVIDIA 设备请求，请升级到兼容的 Container Manager/Compose 版本，或改用自动部署脚本。仅映射 `/dev/nvidia*` 设备文件无法替代驱动库和 NVIDIA 容器运行环境。

### 4. 验证容器运行状态

```sh
sudo docker inspect -f '{{.Image}}' synophoto-cuda
sudo docker logs --tail 100 synophoto-cuda
sudo -u "$PHOTOS_USER" test -S /var/lib/synophoto-cuda/run/worker.sock
```

确认第一条命令显示的镜像 ID 与 Release 清单一致；容器日志应显示使用 `CUDAExecutionProvider` 并开始监听套接字。容器需要以 root 身份运行，以便创建属于 Photos 服务账户所在组的套接字。无需启用特权模式，也不要将套接字权限设置为 777。

### 5. 安装 Photos 原生补丁

```sh
cd /opt/synophoto-cuda
sudo "$PYTHON" install.py check --service-user "$PHOTOS_USER"
sudo "$PYTHON" install.py install --service-user "$PHOTOS_USER"
sudo "$PYTHON" install.py status
```

检查成功后即可正常使用 Synology Photos。导入新照片或等待现有索引任务执行，通过 `sudo nvidia-smi`、Container Manager 容器日志和 DSM 系统日志确认 GPU 推理活动。无需修改照片数据库。

### 6. 容器维护及更新

可以在 Container Manager 中停止、启动或重新启动项目。推理服务暂时不可用时，兼容模型会使用原始 CPU 推理引擎，并定期重试 CUDA 服务。

更新补丁和容器时，请先使用原版本安装器卸载补丁，再停止项目，下载并校验新 Release，拉取 `kenvix/synophoto-cuda:latest`，重新创建项目容器。确认运行中的镜像 ID 与新 Release 清单匹配后，使用新安装器执行检查和安装。不要独立使用自动镜像更新工具更新推理容器。

参考：[群晖 Container Manager 项目管理](https://kb.synology.com/en-global/DSM/help/ContainerManager/docker_project)、[Docker Compose GPU 配置](https://docs.docker.com/compose/how-tos/gpu-support/)。

## 更新 Synology Photos

更新 Photos 套件之前，先卸载补丁。套件更新完成后，启动与补丁匹配的 CUDA 容器，重新执行 `check` 和 `install`。安装器根据 ELF 符号、实际 OpenVINO 接口和已安装的模型生成并验证补丁。兼容的 Photos 新版本可以继续使用同一个补丁版本。

如果新版本更换推理框架、修改了不兼容的 C++ ABI、缺少模型权重或模型结果比较失败，安装程序会保留原套件文件。项目不会强行修改无法验证的二进制接口。

## 离线安装

在可以联网的 Linux amd64 Docker 主机上，将新 Release 对应的镜像导出：

```sh
docker pull --platform linux/amd64 kenvix/synophoto-cuda:latest
image_id=$(docker image inspect -f '{{.Id}}' kenvix/synophoto-cuda:latest)
expected=$(python3 -c 'import json; print(json.load(open("image-manifest.json"))["image_id"])')
test "$image_id" = "$expected" || { echo 'Image does not match the release'; exit 1; }
docker save -o synophoto-cuda.tar "$image_id"
```

将镜像归档和已校验的 Release 文件传输到 NAS，执行：

```sh
sudo docker load -i synophoto-cuda.tar
sudo env SPCUDA_PYTHON="$PYTHON" sh backend/start-worker.sh "$PHOTOS_USER" 0 --offline
```

若 `latest` 已更新到其他版本，可从选定 Release 的清单读取固定的镜像摘要并拉取对应镜像。离线部署必须使用与 Release 匹配的镜像 ID。

## 卸载和恢复

```sh
cd /opt/synophoto-cuda
sudo "$PYTHON" install.py uninstall
```

成功卸载后，如果使用自动部署方式，可执行 `sudo docker rm -f synophoto-cuda` 删除容器；如果使用 Compose，请在 Container Manager 中停止和删除项目。

原始套件文件保存在 `/var/lib/synophoto-cuda/backup`。安装或卸载中断时，使用 `sudo "$PYTHON" install.py recover` 校验并恢复原始文件。自动部署容器时发生中断，可使用 `sudo sh backend/start-worker.sh --recover` 恢复容器。恢复成功前不要删除备份。

## 故障排查

| 现象 | 检查方法 |
|---|---|
| 无法选择 NVIDIA GPU | 检查 DSM 驱动、NVIDIA Container Toolkit 和 Docker GPU 设备请求 |
| 容器无法启动或 CUDA 初始化失败 | 运行 `sudo nvidia-smi` 和镜像的 `--check-only`，检查容器日志 |
| 找不到套接字或权限不足 | 检查容器状态、挂载目录、实际 Photos 账户及 GID |
| 模型比较失败或 ABI 不兼容 | 检查安装器输出，保留原始 Photos 套件 |
| GPU 没有推理活动 | 确认存在照片识别任务，查看容器及 DSM 日志是否使用了 CPU 恢复机制 |

容器不接入网络，照片和模型张量仅通过本地 Unix 域套接字传输。模型会话按内容缓存，正在使用的会话不会被逐出。

## 开发与测试

详见[技术设计与验证](docs/cuda-plugin.md)和[项目状态](STATUS.md)。CI 使用同一份原生插件测试四个官方 Photos 套件，并在 Python 3.8.15 和 3.11 环境中执行宿主机测试。Docker 镜像发布到 `kenvix/synophoto-cuda`，`latest` 指向已发布版本的镜像。安装器保留固定的镜像摘要和镜像 ID 校验，以确保对应的插件和容器版本一致。

目前的自动化推理测试使用 CPU 测试模式；真实 NVIDIA GPU 和 DSM 整体照片索引流程需要在具备相应硬件的系统上验证。可以通过手动 NVIDIA 硬件验证工作流运行指定 Release 和 Photos 版本的测试。

基于 [jinlife/Synology_Photos_Face_Patch](https://github.com/jinlife/Synology_Photos_Face_Patch)，采用 GPL-3.0-only 许可证。CUDA 镜像的第三方软件许可见 [THIRD_PARTY.md](THIRD_PARTY.md)。

## Hyper-V GPU-PV / WSL driver sharing

For a DSM guest using `/dev/dxg`, select the explicit GPU-PV backend:

```sh
sh backend/start-worker.sh SynologyPhotos 0 --gpu-mode gpu-pv
```

The guest must already have working dxgkrnl support and matching host driver libraries at `/usr/lib/wsl/lib` and `/usr/lib/wsl/drivers`. This mode passes only `/dev/dxg` and read-only library binds to both the CUDA preflight and persistent worker. It does not require NVIDIA Container Toolkit, `/dev/nvidia*`, privileged containers, or `--gpus all`. Container CUDA/cuDNN dependencies still come from the verified worker image. Native mode remains the default. Do not use the native Compose GPU reservation example for GPU-PV. Restart/recreate the worker after host driver updates or changes to the shared library mounts.

When migrating from a CPU patch, preserve the installed patched files and symlinks first, and restore the matching vendor originals before running the new installer's compatibility check. A `.bak` is usable only if its provenance and Photos version are known; do not assume any file named `.bak` is original.
