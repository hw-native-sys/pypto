# JIT 持久缓存

> **旧 Python 接口示例：** 本页为兼容现有用法保留 `platform=` 调用，
> 这些调用会发出 `DeprecationWarning`；新代码应使用 `backend_type` 和
> `execution_mode`。参见[目标映射](08-entry-points.md#迁移旧-platform-示例)。

持久缓存（persistent cache）默认关闭，可跨进程复用生成代码和完整二进制。
每个 JIT 函数还保留进程内编译对象。缓存包含可执行代码，因此必须信任缓存写入方。

```python
from pathlib import Path

import pypto
from pypto.runtime import RunConfig
from my_kernels import decode

pypto.configure_cache(pypto.CacheConfig(
    enabled=True,
    root=Path("kernel-cache"),
    extra_source_paths=(Path("kernels"),),
    extra_fingerprint="model-config-v1",
))
prepared = decode.warmup(config=RunConfig(platform="a2a3"))
print(pypto.cache_stats())
```

这里 `decode` 有完整张量注解。也可以按 `compile()` 的参数规则传入样例张量和标量。预热（warmup）构建所有必要二进制，不初始化 NPU、不执行 kernel；
构建机器仍需要目标编译器、SDK 和主机运行时。

共享的 `pypto.runtime.jit_cache` 模块负责解析编译请求、诊断旁路（diagnostic bypass）、
张量键元数据和编译选项标识。`RunConfig` 与 `CompileOptions` 使用相同的编译器关键字映射。
AST 源码和全局变量来源、标量语义、依赖布局及产物存储仍由前端负责。
抽取此边界时保留现有 AST 序列化键的顺序和张量记录名称，因此仅移动实现不会使持久化产物失效。

## 请求流程

1. 捕获特化、源码命名空间、有效编译选项和缓存策略。诊断及显式输出请求重新编译。
2. 建立源码、额外应用输入标识，以及所选策略对应的工具链标识。无法验证的输入报告旁路（bypass）。
3. 查询兼容的进程内对象；持久对象还需要匹配捕获的缓存根目录及只读策略。
4. 读取 GENERATED 的 JSON 提示，选择 READY 契约并完整校验 READY 产物。提示缺失或不可用时，
   在同一 key 下进行有上限的 READY 查找；仍未命中则校验并恢复 GENERATED。
5. 未命中时，在按 key 去重的事务中私有构建、打包 extern、重新检查可变源码，发布不可变 GENERATED。
6. 普通执行或 warmup 完成二进制事务并发布 READY。后续进程加载 READY 时不运行编译阶段。

`compile()` 不执行 kernel，也不承诺二进制完整。普通执行自动发布缺失二进制，调用方
无需单独 load/store。`specialize()` 和 `lower()` 始终直接生成 IR。新编译对象保留
`.program`；从缓存恢复的对象 `.program is None`，包括其他进程赢得构建竞争的情况。
需要 `compile()` 返回 IR 时关闭持久缓存；此时单独选择兼容的私有对象。

对于 L3 分布式程序，持久缓存键排除 `DistributedConfig` 中的
`device_ids`、`num_sub_workers` 和已弃用的 `aicpu_thread_num` 字段。恢复时绑定调用方的配置，
省略时使用默认值。配置不同的请求在进程内缓存中保留独立的对象。磁盘缓存键仍包含
由 `PassContext` 选择的编译期 Simpler 运行时 ABI。

可写缓存中的构建跨协作进程去重。私有回退只合并同一进程内重叠请求；无效或不可写缓存、
只读未命中不提供跨进程私有构建去重。编译错误向调用方传播，允许重试。不支持的 extern
打包或构建期间变化的应用源码保留为私有结果。

### Extern 内核的头文件搜索目录

在真机和模拟器上，缓存均保留 `@pl.jit.extern(include_dirs=[...])` 的目录顺序，
并将本地头文件复制到生成的产物中。对于已识别的 CANN 安装目录或固定版本的 PTO-ISA
检出目录，产物记录 SDK 名称和相对于其根目录的规范路径。SDK 头文件保留在安装目录中。
缓存键包含 CANN 安装版本或 PTO-ISA 修订号，因此指向同一目录的符号链接共用缓存条目，
版本变化时则使用新条目。对于从编译器隐式附加的 Simpler 运行时或 PTO-ISA 头文件目录
解析到的引号 `#include`（如 `"tensor.h"`、`"intrinsic.h"`），打包阶段按与
`KernelCompiler.compile_incore` 一致的搜索顺序识别为运行时/SDK 头文件，校验其不逃逸
安装根目录，并由 runtime / PTO-ISA 工具链身份覆盖，不复制到产物中。

`ASCEND_HOME_PATH` 可以指向 CANN 安装根目录或其架构子目录。使用
`pypto.runtime.pto_isa_include_dir()` 选择固定版本的 ISA 头文件。查找 READY 条目时，
PyPTO 使用当前进程已解析的检出目录。从 GENERATED 晋升为 BINARY_READY 时，PyPTO 校验
记录的 SDK 版本，并确认每个外部头文件目录均与声明的引用一致，且解析后位于已安装的 SDK 内。

## Program 构建职责

`pypto.runtime.kernel_compiler.KernelCompiler` 负责调用编译器、链接、临时输出目录
和二进制校验。它查询已安装 Simpler SDK 的元数据，不再继承 SDK 编译器或调用其
构建方法。这些行为适用于现有 runtime pin，不引入 kernel 执行，也不改变 program 调用语义。

CPU 模拟器使用 SDK 提供的完整 incore 编译参数，包括请求的 A2/A3 或 A5 目标
架构及导出的准入标记。仅使用通用 Host 编译器参数不能选择模拟器架构。未显式
指定 PTO ISA 根目录时，编译过程解析 SDK 固定版本的根目录，使强制包含的目标
头文件与 runtime 使用相同的指令定义。

| 原来继承的职责 | 当前负责方 |
| -------------- | ---------- |
| SDK 根目录、工具选择、目标参数、runtime 头文件和辅助源码 | Simpler 元数据查询，由 PyPTO 消费 |
| AICore 编译和 `kernel_entry` 链接 | PyPTO `KernelCompiler.compile_incore` 使用 Simpler 的参数和链接脚本把[入口放在偏移零处](language/07-external-kernel-contract.md#原始设备镜像入口) |
| 模拟器 kernel 共享库 | PyPTO `KernelCompiler.compile_incore` |
| Orchestration 共享库、Build-ID 和 Host 线程参数 | PyPTO `KernelCompiler.compile_orchestration` |
| 成功或失败后的临时输出校验与清理 | PyPTO；可选 `build_dir` 指定临时目录的父目录，不保留中间文件 |
| Callable 组装、二进制发布与恢复 | 现有 PyPTO device runner、prebuilt loader 和 artifact store |

HBG orchestration 使用 Host 编译器；TRB 在模拟器上使用 Host 编译器，在真实设备目标上
使用 AArch64 编译器。SDK 声明的辅助源码必须存在，缺失时在调用编译器前报错。
编译命令保留 SDK 的相对路径形式和工作目录，生成的输出均放在 PyPTO 管理的临时目录
或产物目录中。构建和恢复不初始化 Worker，也不执行业务逻辑。

每次编译器或链接器调用的超时时间默认为 900 秒。创建编译器前可通过
`PYPTO_COMPILER_TIMEOUT` 设置正的有限秒数来覆盖默认值。该限制针对单次调用，
不是整个 program 构建的总时限。超时抛出标明构建阶段的 `RuntimeError`，
清理临时输出，失败的构建不会发布缓存有效标记。

可变 program 输出目录使用 binary-context schema 2。成功的事务记录构建上下文和可复用
二进制文件的 SHA-256 摘要。下一次事务保留校验通过的文件，删除内容变化或未记录的文件，
按需重建缺失文件。旧格式需要重建一次。组装前删除有效标记，成功后才重新发布，因此失败
或中断的事务不能让部分输出被视为有效产物。

持久 GENERATED 条目仍只证明源码身份，晋升时在私有目录中构建二进制，不信任继承来的
可变二进制作为 READY 依据。完整 READY 条目沿用已有清单校验，恢复时不调用编译器，
也不写缓存，包括只读恢复。目录锁和 key 锁保留现有并发契约，不引入第二套缓存存储。

## 配置

`CacheConfig` 不可变。完整的每次调用 `RunConfig.cache_config` 优先于
`configure_cache()` 进程默认值，再优先于环境配置。不同层级的字段不会部分合并。

| 字段 | 默认值 | 含义 |
| ---- | ------ | ---- |
| `enabled` | `False` | 启用持久查找和发布。 |
| `root` | `None` | 使用 `~/.cache/pypto/jit`；显式相对路径在捕获请求时解析。 |
| `readonly` | `False` | 缓存根目录内禁止写入、锁和字节码；私有构建及运行输出位于根目录外。 |
| `extra_source_paths` | `()` | 每次请求按内容哈希文件，或递归哈希目录中的 Python 源码。缺失输入旁路复用。 |
| `extra_fingerprint` | `None` | 额外应用版本或配置标记，不能替代缺失的工具链证据。 |

环境配置使用 `PYPTO_CACHE`、`PYPTO_CACHE_DIR`、`PYPTO_CACHE_READONLY`。
布尔值仅接受 `0` 或 `1`，非法值抛出 `ValueError`。`configure_cache(None)` 恢复
环境及默认配置优先级。进行中的请求保留已捕获的策略；配置变化不清零统计、不删除文件。

```python
readonly = RunConfig(cache_config=pypto.CacheConfig(
    enabled=True,
    root=Path("kernel-cache"),
    readonly=True,
    extra_source_paths=(Path("kernels"),),
    extra_fingerprint="model-config-v1",
))
compiled = decode.compile(config=readonly)
with_ir = decode.compile(config=RunConfig(cache_config=pypto.CacheConfig(enabled=False)))
```

切换存储策略时重复提供应用标识输入。只读未命中可以私有构建，因此 warmup 成功不代表
共享发布成功。运行目录及私有构建树随编译对象保持有效；没有在线清理或淘汰 API。
离线删除缓存条目或锁文件前须停止所有消费者。

缓存策略由 JIT 在选择编译对象前消费，不传入编译器选项或逐次启动选项。
`PYPTO_PROG_BUILD_DIR` 指定新建私有构建和运行目录的父目录；未设置或为空时使用
工作目录的 `build_output`。此设置不强制编译，也不改变产物身份。应在启动服务前设置；
已有缓存对象保留原运行目录，新恢复对象使用当前设置，不复制共享产物，其 `output_dir`
仍指向共享产物。若私有父目录位于缓存根内，则使用不可预测、权限为 0700 的临时
父目录隔离私有构建和运行输出，不对 `TMPDIR` 执行写探测。此回退父目录可能在缓存命中
时创建，并随编译对象保留，不自动清理。

逐次调用显式请求输出、dump 或编译 profiling 时，仍实际执行编译。
`PYPTO_EMIT_DEBUG_RUNNER` 和 `PYPTO_REBUILD_FROM_PTO` 仅在显式启用时请求重新编译；
`0`、`false`、`no`（忽略大小写及两端空白）关闭此请求。已设置为空字符串时，保留
原有的启用/默认行为。关闭调试脚本生成，不会删除不可变共享产物中已存在的脚本。

## 工具链支持与开销

默认的 `PYPTO_CACHE_IDENTITY=build` 标识本次编译实际选择的工具，并与缓存构建时的
身份匹配；不会另外增加 expected 版本或 pin 一致性审计。

| 组件 | 身份依据 |
| ---- | -------- |
| PyPTO | Python 包源码与打包的代码生成模板内容、实际导入扩展的完整 GNU ELF Build-ID、运行中 Python 解释器的版本及 ABI、解析后的可执行文件路径与原生 Build-ID（或内容摘要）。 |
| Runtime | 干净的源码 checkout 版本或安装构建版本、实际原生扩展 Build-ID、Python 源码及可用的 runtime/PTO-ISA 构建元数据；源码 checkout 有未提交更改时绕过持久缓存。 |
| PTO-ISA | runtime 的 `pto_isa.pin` 选定的版本；仅编译未命中时获取并校验 checkout。 |
| PTOAS | 标准 wheel 启动器使用选中的 Python 解释器版本、ABI 缓存标记和原生 Build-ID（或内容摘要），以及该解释器实际选中的 PTOAS wheel 的 `METADATA`/`WHEEL`/`RECORD`、NumPy wheel 记录、原生编译器 Build-ID、启动 `.pth` 文件与探测实际观察到的非标准库启动模块；`ptoas`、`ptodsl`、`TileOps` 和 `SoftOps` 的包来源及搜索路径必须位于该 wheel 内，外部重定向会绕过持久缓存。仅支持 PTOAS→NumPy、NumPy→无依赖，其他声明的依赖会绕过持久缓存。缺少启动或 wheel 证据仍会绕过持久缓存。非 wheel 包装启动器（如 `ptoas.sh` 或其他可执行 shell wrapper）使用启动器的调用路径、解析后路径、文件内容摘要、经 `check_ptoas_version()` 校验的完整 `ptoas --version` 输出以及 Python 解释器/导入选择覆盖项（`PTOAS_PYTHON`、`PYTHONPATH`、`PYTHONHOME`、`PYTHONUSERBASE`、`PYTHONNOUSERSITE`、`PYTHONSAFEPATH`）；不可执行、`--version` 执行失败或版本不受支持的启动器会绕过持久缓存，若原地替换底层二进制而未改变 `--version` 输出或启动器脚本，需更新 `PYPTO_CACHE_EPOCH` 或清空缓存。独立 ELF 使用 Build-ID。 |
| 设备及编排工具链 | 选中的编译器路径/版本、调用入口及实际执行的 GCC 驱动的 Build-ID、GCC 辅助程序 Build-ID、CANN 安装构建版本及链接器 Build-ID；无法识别编译器 wrapper、实际执行的 GCC 驱动或 CCEC 编译器或设备链接器为非 ELF 启动脚本，或缺少 CANN 构建版本时绕过持久缓存。CCEC 编译器和设备链接器必须是可执行的 ELF 文件；没有 Build-ID 的 ELF 文件使用内容摘要。 |

原生文件缺少可用 Build-ID 时回退到内容哈希。Build-ID 从小型 ELF note 读取，不读取
整个动态库。wheel PTOAS 探测不导入其编译器包；选中解释器的启动搜索路径和钩子文件
以及探测实际观察到的非标准库启动模块（包括 `sitecustomize`/`usercustomize`）
的文件内容也参与 key。仅仅存在可执行启动钩子不会禁用持久缓存或进程内对象复用。
此检查不会引入编译器包的完整导入。

这些是可观察的启动证据，并非完整的依赖追踪：`python -c` 探测无法复现任意控制台
脚本启动逻辑。例如，钩子可能仅在 `sys.argv[0] != "-c"` 时导入某个辅助模块；只修改
该模块可能不会改变缓存身份。存在此类条件启动行为的环境，在这些未被观察到的输入
变化时，必须更新 `PYPTO_CACHE_EPOCH`、清空缓存或禁用缓存。对钩子文件计算哈希，
并不等于识别了它在运行时可能加载的全部文件。缺少启动证据时仍绕过持久缓存，
不生成共用的 `UNKNOWN` key。现有 runtime ABI 及 PTOAS 最低版本检查仍在原有路径执行。
带有 `_online` 构建目录的 PTOAS 包会绕过持久缓存，因为本地扩展重编可能不会改变
报告的版本。

Python 根目录和原生扩展位置来自实际导入结果，支持 `pip install`、`pip install -e`
及 `PYTHONPATH`，包括源码 Python 配合 editable 安装扩展的布局。不单独依赖包分发
元数据来判断实际导入的 PyPTO 编译器。

此策略信任发布的原生构建/版本标识，不扫描系统头文件、Python 标准库或传递动态库
依赖。源码 runtime checkout 必须没有已跟踪或未跟踪的 Git 更改。若修改已安装的输入而
没有更新版本标识，应设置新的 `PYPTO_CACHE_EPOCH` 或清空缓存。进程内安装文件应保持
不变，替换后重启进程。
应用的额外源码仍逐请求重新读取。
进程内 memo 和持久化身份承担不同职责：`cwd`、`PATH` 或工具选择环境变量
（`ASCEND_HOME_PATH`、`PTOAS_ROOT`、`PTOAS_PYTHON`、`PYTHONPATH`、`PYTHONHOME`、
`PYTHONUSERBASE`、`PYTHONNOUSERSITE`、`PYTHONSAFEPATH` 以及 `CCACHE_*` wrapper
覆盖项）变化会重新发现工具，相对路径对应的编译器元数据也会重新解析。它们的原始
取值不进入 build identity：若最终识别出的工具和依赖相同，磁盘缓存身份保持不变。
非 wheel 的 PTOAS wrapper 脚本属于例外：由于不经过 `_PTOAS_PROBE` 探测，其
build identity 会保留原始 Python 选择环境变量取值（`PTOAS_PYTHON`、`PYTHONPATH`、
`PYTHONHOME`、`PYTHONUSERBASE`、`PYTHONNOUSERSITE`、`PYTHONSAFEPATH`，以及路径条目
为相对路径或空条目时的 `cwd`），因此对于 wrapper 启动器，指向同一目录但写法不同的路径
（例如 `/opt/mods` 与 `/opt/mods/`）可能产生不同的缓存身份。
实际选中的路径/构建仍参与身份，因此切换或移动工具可能导致未命中。策略与执行期
覆盖项（`PYPTO_CACHE_IDENTITY`、`PYPTO_CACHE_EPOCH`、平台、runtime 名称、
sanitizer、incore 选项、`PYTHONOPTIMIZE` 以及规范化后的 `LD_LIBRARY_PATH`）仍保留在
build key 中。未设置或空字符串 `LD_LIBRARY_PATH` 不引入搜索目录，也不会捕获 `cwd`；
仅当非空的 `LD_LIBRARY_PATH` 包含相对路径或空条目（以 `:` 或 `;` 分隔）时，执行目录
`cwd` 才参与身份，仅包含绝对路径时，`chdir` 不会因此使缓存失效。build 策略下的编译器
发现以 `KernelCompiler.project_root` 解析可执行文件、GCC 辅助程序和 wrapper 配置，
并在该目录运行编译器探测，与实际二进制编译保持一致。
`PYPTO_CACHE_IDENTITY` 和 `PYPTO_CACHE_EPOCH` 继续提供独立命名空间。

`PYPTO_CACHE_IDENTITY=content` 保留之前的 Linux 依赖清单：ELF 依赖闭包、编译器资源、
隐式 include、链接输入和 Python/native runtime 内容。它仍保留原有 PTOAS/CANN
报告版本及经验证 PTO-ISA revision 的快捷路径，不代表对所有厂商文件逐字节审计。
不支持的启动器、sanitizer 构建以及 `CPATH`、`COMPILER_PATH`、`GCC_EXEC_PREFIX`、
`LIBRARY_PATH` 等未建模隐式搜索覆盖会绕过
缓存。两种策略均通过 `cache_stats().last_bypass_reason` 报告原因，身份相互隔离。

两种策略均在以下部署契约下支持 `LD_PRELOAD` 和 `LD_AUDIT`：注入可以用于内存分配或
观测，但不能改变编译器选择、编译输入或生成语义。不维护库名白名单，也不新增预加载
库发现或哈希。元数据探测移除这两个变量及加载器跟踪/性能分析设置（`LD_DEBUG`、
`LD_DEBUG_OUTPUT`、`LD_PROFILE`、`LD_PROFILE_OUTPUT`），避免注入依赖和诊断输出进入
工具链身份。服务及实际编译保留原环境。这只规范化探测，不会卸载父进程已加载的库，
也不是对任意注入代码的隔离。

如果注入确实影响编译，部署方必须通过 `CacheConfig.extra_fingerprint` 或
`PYPTO_CACHE_EPOCH` 标识全部相关输入，并在输入变化时更新该标识，否则应禁用缓存。
标识应在缓存查找之外预先准备；它是调用方声明，不是自动依赖审计。`CPATH`、
`LD_LIBRARY_PATH` 等搜索变量不能当成加载器诊断处理：前者仍不支持，后者保留现有的
选择及身份处理。额外源码文件仍逐请求读取，不要为了开启复用而把 allocator 库加入其中。

缓存产物仍进行完整 manifest/内容校验。新打包的产物携带 `kernel_config.json`，READY
发现无需执行 Python 配置。恢复复用 lookup 已验证的 manifest，直接构造原生 callable，
无需导入 Worker/通信初始化模块。
若 GENERATED 槽缺失或损坏，查找最多收集同一 artifact key 下 32 个名称匹配的 spec
目录。遇到第 33 个匹配目录即停止，不继续遍历剩余条目，也不验证候选产物。
不匹配的名称和符号链接不计数。未超过上限时，每个候选 READY 目录自身的 JSON
必须推导出与目录一致的 spec 摘要，且通过完整 manifest/产物
校验；多个有效候选会被拒绝。

用独立进程测量首次命中：

```bash
PYTHONPATH=python python tests/benchmarks/jit_cache_latency.py \
  --cache-root /tmp/pypto-jit-benchmark --runs 5 --output build/jit-latency.json
```

验证 wheel 时使用安装环境的 Python 并去掉 `PYTHONPATH`。第一个子进程填充缓存，
其余每个测量进程都必须 READY 命中且无构建、无 bypass。计时包含首次身份检查、首次
warmup 及 callable 恢复，不包含进程启动、初始 import、张量创建和设备执行。慢速探测
回退、文件系统冷页或大型产物可能超过 100 ms；这是测量目标，不是延迟保证。
没有使用基于文件时间戳的跨进程身份 memo。

## 统计与 CLI

`cache_stats()` 返回不可变、线程安全的进程内快照，不扫描磁盘、不清零。
计数包括 `requests`、`object_hits`、`ready_hits`、`generated_hits`、`misses`、
`invalid_entries`、`storage_errors`、`generation_builds`、`binary_builds`，
耗时累计为 `lookup_ns` 和 `build_ns`。以下字段区分未使用持久缓存的原因：

| 字段 | 含义 |
| ---- | ---- |
| `disabled_requests` | 未开启持久缓存的请求，包括私有对象命中。 |
| `forced_rebuilds` | 诊断或显式输出要求强制编译的请求，与是否开启持久缓存无关。 |
| `bypasses` | 已开启持久缓存，但标识或打包不可用、源码变化导致的回退。 |
| `last_bypass_reason` | 最近一次已开启缓存的旁路原因；尚未发生时为 `None`。 |
| `last_miss_reason` | 最近一次持久缓存未命中的字段级短摘要差异诊断；尚未发生时为 `None`。 |

可写发布完成后，存储会以尽力而为方式在 `<cache_root>/.diagnostics/<source_digest>.json`
原子写入非权威诊断 sidecar，仅保存各字段短摘要（绝不保存原始环境变量值）。持久缓存
未命中时（包括只读模式），解析器读取 sidecar 并比对当前请求字段，输出差异字段名并
更新 `last_miss_reason`。缓存命中不读写 sidecar，sidecar I/O 失败不会导致查找或构建失败。

未开启缓存和强制重编不增加 `bypasses`。这些计数并非互斥：未开启持久缓存的诊断请求
同时增加 `disabled_requests` 和 `forced_rebuilds`。初始查找每请求计数一次，锁内复查
不增加请求数。未命中后遇到不支持的打包输入，还会增加一次旁路计数。无效条目与存储
错误为额外事件；存储错误根据结构化状态统计，不依赖诊断文字。构建计数反映实际阶段，
耗时不包含设备执行。比较数值字段的快照差值得到区间统计；`last_bypass_reason` 和 `last_miss_reason` 是累计上下文。

```bash
python -m pypto.jit warm --module my_kernels --config warmup.json
python -m pypto.jit stat --root kernel-cache
```

```json
{
  "schema_version": 1,
  "cache": {"enabled": true, "root": "kernel-cache"},
  "requests": [
    {
      "kernel": "decode",
      "run_config": {"platform": "a2a3"},
      "tensors": {"x": {"shape": [1, 128], "dtype": "FP16"}},
      "scalars": {"block_size": 128}
    }
  ]
}
```

CLI 导入指定的可信模块，只解析显式列出的模块级 JIT 函数，在任何构建前校验完整列表。
路径相对于配置文件；张量元数据使用无需数据分配的 meta tensor，注解完整时可以省略。
支持 `FP16`、`BF16`、`FP32`、`INT8`、`INT16`、`INT32`、`INT64`、`BOOL`。
标量为有限 JSON 数值或布尔值；它们只用于完成绑定，不再选择产物——标量参数是运行期值。
除非请求同时给出样例张量（此时绑定按位置进行），否则可以省略标量。

可序列化的 `run_config` 字段为 `platform`、`strategy`、`memory_planner`、`sync_strategy`、`enable_software_pipeline`、
`allow_reg_spill`、`distributed_config`、`dump_passes`、`dump_ptoas_passes`、`save_kernels`、
`save_kernels_dir`；枚举使用 Python 成员名。分布式设置支持 `device_ids`、
`num_sub_workers` 和 `runtime`。旧配置仍可包含 `aicpu_thread_num`，但线程数由平台自动选择。
`allow_reg_spill` 默认为 `false`，因此生成的 A5 `reg_scope` VF helper
会使用 `--cce-disable-vf-stack-reserved-ubuf` 编译。设为 `true` 可允许寄存器 spill。
两种设置使用不同的缓存键。Bisheng 编译失败时保留原始诊断。
预热结果区分共享及私有准备，失败
返回非零退出码。`stat` 仅读取 JSON 清单及声明的负载大小，不导入缓存代码、不获取
写锁、不修复条目。

内部契约参见[产物标识](08-artifact-identity.md)与[不可变存储及运行时协议](09-artifact-store.md)。
