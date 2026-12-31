# EmitC 与 VPTO VF 执行接入

默认 pipeline 在 SIMT 提取之后、SSA 和 mixed-kernel 拆分之前，将寄存器区域提取为
`FunctionType.VF` 辅助函数。Codegen 消费显式调用和函数定义，物理 UB 偏移在 caller
完成内存规划后绑定。参见[作用域提取](../passes/01-outline_simt_scopes.md#outlineregscopes)。

显式 `pl.reg_scope()` 可以通过常驻运行时（persistent runtime）在 A5 AIV
kernel 内执行。普通 Tile 操作使用 EmitC，每个寄存器作用域生成一个独立编译的
VPTO helper。本功能扩展 typed VMI lowering，不改变 DSL，也不自动选择向量作用域。

## 产物与执行

```mermaid
flowchart TD
  IR[完成内存规划的 A5 AIV 函数] --> Bundle[PTOCodegen.generate_bundle]
  Bundle --> Caller[Caller PTO: Tiles 与带注解 adapter]
  Bundle --> Helper[Helper PTO: UB 指针与视图偏移]
  Caller --> EmitC[PTOAS EmitC 与 caller 同步]
  EmitC --> Wrapper[C++ kernel_entry wrapper]
  Wrapper --> CallerObj[kernel.o]
  Helper --> Native[PTOAS 插入 VF 同步并生成 AIV 对象]
  Native --> HelperObj[通过 ld.lld -r 添加逻辑导出名]
  CallerObj --> Link[ld.lld: kernel_entry 位于首部]
  HelperObj --> Link
  Link --> ELF[验证链接后的设备 ELF]
  ELF --> Text[提取 .text 字节]
  Text --> Core[CoreCallable child]
  Core --> Chip[包含 orchestration 的 ChipCallable]
  Chip --> Worker[A5 常驻 ChipWorker]
```

`PTOCodegen.generate()` 保留组合的 typed VMI 表示，供诊断使用。执行路径使用
`generate_bundle()`，把 helper 写入 `vpto/<kernel>/`，并生成记录符号、参数类型、
effects 与偏移的 manifest。`kernel_config.py` 通过 `vpto_sources` 关联这些路径。
多个显式作用域生成多个 helper，最终链接进同一个 kernel。

Bundle 将 helper 产物与调用入口分开记录。`helpers` 中每个产物只保存一次；
沿用的 `VFHelper` 类型也通过 `kind="simt"` 承载 SIMT helper。
`entry_helpers` 将每个已生成的 InCore 函数名映射到它使用的 helper 符号列表，
入口名称按字典序排列，同一列表中的符号不重复，并按首次使用顺序排列。
没有 helper 的入口对应空列表；SIMT 定义和 adapter 不属于入口。
复用的 SIMT 产物可以出现在多个入口的列表中，无需重复生成源码。
每次代码生成都会重置该关系，已返回的 bundle 保留各自的元数据。
执行驱动将该关系保存在第 5 版 helper manifest 中，并按生成的入口名称向
kernel 配置添加 `vpto_sources`。对于 mixed Group，只有 AIV 入口链接 VF helper，
AIC 入口没有 helper 依赖。Grouped SIMT 执行仍不受支持。

VF 根据 AIV 调用点的实际参数绑定存储。规划的 Tile 共用捕获项中最低的 UB 地址。
对于 C2V 接收值，适配器通过 `pto.tile_buf_addr` 取得本轮实际槽位的指针。
同一接收值上连续、偏移已知的窗口共用该指针。编译器检查局部规划的分配与所捕获
FIFO 的预留区互不重叠。manifest 的 `capture_base_indices` 记录各捕获项使用的
指针形参序号（标量为 −1），`capture_byte_offsets` 记录相对该指针的字节偏移。
VMI 在具体访存指令上再计入一次 Tile view 的元素起点。

PyPTO 在每个 VF 调用点检查局部 UB 共享基址。如果规划的字节地址是 32 的倍数，
就生成一次 `pto.assume_divisible`，后续的指针类型转换和偏移计算共用其结果。
如果基址未对齐，则从地址最低且已对齐的局部捕获项开始共享这条证明，更低地址
的捕获项仍使用原始指针。

局部 C2V FIFO 的槽位索引可以在运行时变化。如果 UB 预留区基址和槽宽都是
32 字节的倍数，每个槽位的起始地址都满足 32 字节对齐。PyPTO 为每个独立的
接收指针生成一次对齐假设，所有切片从该指针派生。无法证明对齐的基址不添加假设。
PTOAS 会结合视图起点和访存偏移，检查每次带掩码 VMI 写入的最终地址。

## 两层同步边界

| 边界 | PyPTO 提供的信息 | PTOAS 完成的工作 |
| ---- | ---------------- | ---------------- |
| Caller | SIMD adapter 上的 Tile 参数与 `pto.tileop.effects` | 通过流水事件或屏障保证搬运和调用的执行顺序 |
| VF body | 规划的 UB 和 FIFO 指针基址、常量偏移、VMI 内存操作及作用域策略 | 自动模式下为重叠的 WR、RW、WW 访问插入屏障 |

Caller adapter 在依赖分析期间保留 Tile，只有 adapter 函数体才通过
`pto.tile_buf_addr` 取出 UB 指针并调用 helper。Tile 捕获项标记为 `read`；只要有
store 就标记为 `readwrite`；标量标记为 `none`。Effects 覆盖整个捕获 Tile。
Masked store 使用 `readwrite`，表示未激活 lane 的内容需要保留，不表示硬件实际
读取了这些 lane。

PyPTO 将调用方同步交给 PTOAS。在 A5 上，PTOAS v0.85 可能无法分析适配器内部嵌套的
helper 调用，因而在适配器调用前后各插入一个 `pipe_barrier(PIPE_ALL)`。这可能减少
流水重叠。正常的 kernel 尾部同步仍保留。调用边界契约依赖 A5 VF 完成语义，因此当前限定为 AIV helper。

默认 `pl.reg_scope(auto_sync=True)` 模式下，PTOAS 负责 VF 依赖分析与屏障
插入，包括通过 SSA 数据依赖证明的执行顺序。`pl.reg_scope(auto_sync=False)`
为该 helper 传入 `--enable-vecscope-mem-bar=false`，由作者通过仅语句形式的
`pl.reg.mem_bar(kind)` 提供所需的作用域内 UB 屏障。PyPTO 不覆盖其他插入
设置，其默认值由所选工具链决定。每个生成的 helper 源码头部携带
`// pypto.reg_auto_sync: true` 或 `false`，运行时编译与缓存身份从同一源码
快照解析策略，因此独立 helper 的混合策略及产物搬迁均保留策略。旧的无标记
helper 保持自动同步。合并诊断输出 `generate()`（含 `skip_ptoas=True`）
拒绝手动作用域，须用 `generate_bundle()` 编译。调用方 effects、DMA 与 kernel
尾部同步继续生效。
PTOAS 负责依赖分析，并按该 helper 的同步策略生成设备代码。编译器诊断会传递给调用者。

自动模式下，索引 gather/scatter 依赖PTOAS v0.77 或更新版本，对同一 vecscope 内
未知访存范围的 RAW/WAR/WAW 依赖进行保守同步。该版本包含
[PTOAS #1730](https://github.com/hw-native-sys/PTOAS/issues/1730) 的修复，
PyPTO 不再为每次索引访问添加 `VV_ALL` 屏障。Caller/helper 边界与 GM 同步
继续使用已有机制。

## 设备代码与 ABI

LLVM 的 `ptr addrspace(6)`、PTO 的 `!pto.ptr<f32, ub>` 与 caller 的
`__ubuf__ float*` 必须描述相同的 UB 地址空间和传参 ABI。PyPTO 对每个普通 VF helper 调用一次 PTOAS，
传入 `--emit-vpto-device-object` 和该 helper 的同步策略。PTOAS 使用 SDK 选择的
CANN 工具链生成可重定位的 AIV ELF。EmitC 调用方单独编译。

若 PTOAS 生成的可见设备函数带有 CANN ABI 后缀（`.vector` 或 `_mix_aiv`），
PyPTO 会通过可重定位链接补上逻辑名。例如，调用方可用 `helper` 引用对象中的
`helper.vector`。最终设备链接会在调用方和所有 helper 对象中解析引用。
缺少定义时，链接器会在报错中给出未解析的符号名。
源码快照、编译器版本、选项和原生对象 ABI 版本均参与二进制缓存标识。

对于 A5 VPTO helper，PyPTO 将每个组件的 VMI 布局搜索 frontier 上限设为 512 项。

运行时接收原始代码字节。本路径只提取 `.text`，因此链接后的镜像必须满足：

- 非空 `.text`，可执行的小端 AI Core ELF64。
- `kernel_entry` 位于 `.text` 开头，运行时从这里开始执行。
- 没有未解析符号或剩余重定位。
- 没有其他非空的已分配 section，包括 `.rodata`、`.data` 和 `.bss`。

符号表和调试表仅供构建时使用。运行所需的代码和数据都必须能随通过校验的
`.text` 一起装载。结构检查不能证明任意手写机器码都与装载位置无关；helper
仍必须遵守设备调用 ABI。

### A5 VF 内联实验

编译前设置 `PYPTO_INLINE_VF=1`，让 Bisheng 将 `pl.reg_scope()` 生成的封装函数
内联到 AIV 调用方。默认仍分别编译并链接。切换此选项会使用不同的 JIT 和单核缓存条目。
对已预编译的设备镜像，需要重新构建才能切换模式。

PTOAS 按各作用域原有的同步策略生成 LLVM IR。PyPTO 只给导出的封装函数添加
`alwaysinline`，再用 CANN SDK 的 `llvm-link` 合并模块，在编译调用方时导入
bitcode。VF 栈保护对整个调用方生效，因此同一内核导入的作用域必须使用相同的保护策略。
导入或溢出检查失败会中止构建。标量访存 helper、SIMT 和没有策略标记的旧版对象仍独立链接。

内联针对封装函数的标量调用。设备仍执行 VF 指令。其他标量调用可能保留，代码体积
也可能增加，对比两种构建时应检查反汇编中的调用目标。

## 当前可执行子集

| 属性 | 当前支持 |
| ---- | -------- |
| 目标 | A5、AIV、ONBOARD |
| Tile 存储 | `MemoryPlanner.PYPTO` 和 `MemoryPlanner.DSA_RP` 都在生成 VF 代码前确定物理地址。VF 不支持将地址分配交给 PTOAS。 |
| 分组 | 独立 AIV，或包含一个 AIC 函数和一个 AIV 函数的 mixed Group；同一个 AIV 函数可以在一个或两个 vector lane 上执行 |
| 作用域 | 寄存器操作、有符号标量递推、标量分支和最多四层嵌套的硬件循环 |
| 内存 | 前端与 PTOAS 支持的寄存器读写和索引访存；支持不同 dtype 及 FIFO 与局部 UB 混合捕获 |
| 别名 | 同一接收值的别名共用指针、静态 view 位移、store SSA 别名 |
| Mask 与标量 | 运行时 mask 与受支持的标量捕获 |
| 打包 | 源码 artifact 迁移、包含 helper 标识的二进制缓存 |

Mixed Group 的 VF 可以直接在 AIV 的 FIFO 槽位上修改 Cube 结果。调用方让槽位跨
VF 调用和后续 Tile 消费者保持有效。在 `tfree` 前，调用方通过一个 SIMD 适配器将
归还槽位建模为 PIPE_V 对该 Tile 的 `readwrite`。当 GM store 还在读取槽位时，
PTOAS 据此插入 MTE3 → V 事件对。调用方手写 `get_buf` / `rls_buf` 时，需要使用
`sync_strategy=passes.AutoSyncStrategy.EVENT` 并在两端保留 `ptoas_buffer_id_sync=False`。使用 BUFID 时，
分配器会跳过该调用方，无法保证 GM 写完再归还槽位。PyPTO 在编译和回放编辑过的 PTO
时都会检查这一点。若只有另一端手写静态令牌，FIFO 调用方仍可自动插入同步。
调用方显式使用 `set_flag` / `wait_flag` 时，PTOAS 可能跳过自动事件插入，因此 PyPTO 也会拒绝这种组合。
参数支持的 Tile、跨行不连续或动态起点的 FIFO 窗口、
未分组 peer、更广泛的 Group 组合、grouped SIMT、设备对象的 CPU 模拟执行、
依赖额外运行时服务的 Bridge 操作及一般 helper 控制流仍不受支持。
访存模式与对齐约束由前端和工具链检查，支持的组合需要编译与硬件测试覆盖。
具体 dtype、mask 与索引访存契约见[寄存器操作参考](../language/06-register-operations.md)。

例如，下面 mixed 区域中的 BF16 cast 会先物化局部 UB，再执行寄存器尾处理。
该作用域只将前 64 个值乘以 2，其余 960 个值保留舍入后的 matmul 结果：

```python
@pl.jit
def mixed_reg(a: pl.Tensor[[32, 32], pl.BF16],
              b: pl.Tensor[[32, 32], pl.BF16],
              out: pl.Out[pl.Tensor[[32, 32], pl.BF16]]):
    with pl.at(level=pl.Level.CORE_GROUP):
        product = pl.matmul(pl.load(a, [0, 0], [32, 32]),
                            pl.load(b, [0, 0], [32, 32]))
        local = pl.cast(product, pl.BF16, mode="rint")
        flat = pl.reshape(pl.tile.move(local, target_memory=pl.MemorySpace.Vec), [1024])
        with pl.reg_scope():
            value = pl.reg.load(flat, lanes=64)
            flat = pl.reg.store(flat, value=pl.reg.add(value, value))
        out = pl.store(pl.reshape(flat, [32, 32]), [0, 0], out)
    return out
```

`tests/st/runtime/vpto/test_mixed_reg_onboard.py` 覆盖这条路径，以及包含两个 helper
的 split-AIV 变体。测试检查完整输出数值、未修改区域、AIC 符号隔离、AIV 链接、
缓存命中、helper 内容变更失效和产物迁移。直接接收 FP32 的用例在双槽环上连续传送七批不同数据，
覆盖掩码写回、后续 Tile 消费以及归还槽位前的 MTE3 → V 事件。

## 有符号循环状态

普通顺序循环 `pl.range(stop, init_values=...)` 可同时传递 INT32 或 INT64 标量和寄存器。
生成的 `scf.for` 从 0 开始、步长为 1，在 `iter_args` 中保留有符号状态的原始位宽。
只有归纳变量和循环边界使用 `index`。例如，即使剩余长度降到零以下，
`reg.compares` 仍按有符号 `si32` 比较 `i32` 剩余长度。

标量 BOOL 条件在同一个 `pto.vecscope` 中生成 `scf.if`，也适用于单次迭代折叠后保留的分支。
各分支可访问已捕获的 UB 存储，并返回标量、VecReg 或 MaskReg。
两个分支可返回同一已捕获的 Tile 视图。跳过 store 时目标保留原值。分支不能返回 Tensor，循环不能携带 Tile 或 Tensor。含有 squeeze-store 的作用域不支持运行时分支。

## Required hardware loops

A5 PTO codegen 支持 `pl.reg_scope()` 内的规范 `pl.hardware_loop(stop)`，
最多嵌套四层。硬件循环可在迭代间携带 VecReg 和 MaskReg，不支持携带 Scalar、Tile
和 Tensor。`start` 固定为 0，`step` 固定为 1。
整数 stop 可以是静态或动态值。标量捕获 ABI 支持有符号和无符号的 8、16、32、64 位整数以及 index 值。
对于非空循环，只有在静态算出的 stop 超过 65535 时才拒绝。静态求值在能够证明结果时遵循结果 dtype 的语义，
包括窄位宽无符号整数的回绕。无法证明范围的 stop 继续放行；
调用方需要保证计数和内存访问处于有效范围。
硬件循环体不支持运行时分支。所有 VF helper 都不支持 `while`。

指数为非负常量的整数幂（如 `n ** 2`）降低为标量乘法，不增加循环。
标量 PTO emitter 当前不支持动态或负指数；这是算子实现限制，不是 hardware loop 的范围要求。

Codegen 在 `pto.vecscope` 内生成使用 `index` 归纳变量的 `scf.for`。
运行时 `i32` stop 作为标量参数捕获，通过 `arith.index_cast` 转换。
资格检查和回归验证截止于生成 PTO 的边界；PyPTO 不添加硬件循环标记、不改写
LLVM 计数器、不插入内存屏障，也不增加链接后指令校验。后续降低（lowering）、
同步和优化由 PTOAS 负责。

## 运行完整示例

在当前 checkout 构建 PyPTO 及其固定版本 runtime，选择 PTOAS v0.85 或更新版本，
配置匹配的 CANN/Bisheng 工具链，保持 runtime pin 检查开启。先预约空闲 A5 设备，
再运行以下命令：

```bash
python examples/a5/07_vf_emitc_vpto.py \
  --device "$DEVICE_ID" --timeout 600 --output build/vf-add-example
python examples/a5/08_vf_adapter_ub_overlap.py \
  --device "$DEVICE_ID" --timeout 900 --output build/vf-overlap-example
```

输出目录必须是新目录。父进程的超时涵盖编译、设备初始化、执行和退出。两个示例
都保存真实编译产物、命令日志和机器可读结果。记录 hook 观察生产编译器的结果，
不会替换代码字节。

加法示例验证 `n = 0, 1, 63, 64, 65, 127, 128, 1023, 1024`、32 元素 Tensor
offset、哨兵和输入变化。它复用一个常驻 Worker，依次检查冷编译、缓存命中、把
helper 加法改成减法后的失效与数值变化，以及删除原目录后的 artifact 迁移执行。

重叠示例加载一个 640 元素 Tensor slice，建立重叠 view，保存 masked 写入前后的
快照。它同时检查 caller 搬运依赖和 VF 内部 WR/RW/WW 顺序，覆盖前缀/后缀 mask
以及不应变化的哨兵。

## 定向验证

单元测试覆盖 bundle 接口、view 起点、拒绝情况、ELF 检查、helper 缓存和 artifact
路径。`tests/st/runtime/vpto/` 下的硬件测试需要显式开启、预约的 device ID 和超时，
应串行运行：

```bash
PYPTO_RUN_VPTO_ONBOARD=1 PYPTO_VPTO_DEVICE_ID="$DEVICE_ID" \
PYPTO_VPTO_TIMEOUT=900 python -m pytest \
  tests/st/runtime/vpto --platform=a5 -k persistent -v
```

`st-a5-onboard` 使用四个设备 worker 执行 VPTO 上板用例、常驻用例和算子测试。
需要进程隔离的用例单独执行。
VF 用例继续管理自己的常驻 Worker，诊断文件按卡保存。套件通过有超时限制的子进程
使用 ACL 核验所选设备型号，不依赖 `torch_npu`。验收 Worker 显式调用
`check_runtime_pin(checkout_root=...)` 指定源码 checkout，因此通过 wheel 安装的
CI 环境仍会比较扩展编译标记、runtime HEAD 和 checkout 的 gitlink。版本未知或
不匹配都会导致验收失败。每次测试调用分配全新的输出目录，
并限制子进程的执行时间。源码/缓存迁移检查的直接调用也会创建独立的 `run-*`
目录，根目录的 `build-result.json` 指向最近一次运行。其他平台会取消选择
这些仅支持 A5 的测试。`vf-a5-results` CI artifact 在失败时也会保留 JUnit
结果、设备信息、命令日志和编译产物。

仅编译检查、独立 ACL launch 和常驻 Worker 执行属于不同证据。模拟器或 ACL launch
成功不能证明生产 `.text` 已被 Worker 接收并调度。每次运行都应记录工具链版本、
runtime pin、卡号、命令和日志。
