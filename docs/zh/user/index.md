# 环境准备

本教程在 Linux ARM64 主机上使用 CPU 模拟昇腾 A2/A3，运行仓库自带的向量加法测试。宿主机需要 Git、Docker 和 Buildx。Python、编译器和运行时都在容器内准备好，无需昇腾卡。

## 在宿主机上获取源码并构建镜像

克隆 PyPTO 时一并取回子模块。`runtime/` 中的 Simpler 负责执行编译好的 kernel，其版本由 PyPTO 仓库锁定。

```bash
git clone --recurse-submodules https://github.com/hw-native-sys/pypto.git
cd pypto
docker buildx build --load --target sim -f docker/pypto_dev.Dockerfile -t pypto-dev:a3-sim .
```

仓库的 [Dockerfile](../../../docker/pypto_dev.Dockerfile) 有多个构建目标。这里选用 `sim`，它提供 CPython 3.10、CPU 版 PyTorch、pytest、与源码匹配的 PTOAS，以及编译模拟器 kernel 用的 G++ 15。

## 在容器内构建 PyPTO 和 Simpler

在刚克隆的仓库根目录启动容器，将源码挂载到镜像约定的位置。

```bash
docker run --rm -it --shm-size=16g \
  -v "$PWD:/workspace/pypto" -w /workspace/pypto pypto-dev:a3-sim
```

在**容器终端**执行下面的命令。`pypto-build` 编译当前源码中的 PyPTO，再从同一份源码的 `runtime/` 构建并安装 Simpler。这里选择 A2/A3 模拟器所需的运行时目标。

```bash
PYPTO_RUNTIME_BUILD_TARGETS=build_package_a2a3sim pypto-build
```

## 检查环境

在同一个容器终端确认汇编器可用，且 Python 能加载 PyPTO 和 Simpler 的原生绑定。

```bash
ptoas --version
python -c 'import pypto.language, simpler.task_interface; print("OK")'
```

看到 PTOAS 版本号和 `OK` 后，保持该终端打开，进入[快速上手](first-test.md)运行第一个测试。

其他安装方式见[从源码安装](01-installation.md)和[昇腾设备开发容器](04-dev-container.md)。
