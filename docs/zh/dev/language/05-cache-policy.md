# GM 缓存访问策略与 L2 Hint

用 `cache=pl.CachePolicy.BYPASS` 从全局内存（GM）流式读取一个 tile。
A5 标量读写用 `cache=pl.CachePolicy.DCACHE_BYPASS` 绕过本核 DCache。省略 `cache` 使用普通访存。

该策略是*作者声明的契约（contract）*，绝不是编译器推断出来的提示（hint）。因此它必须
显式书写，粒度二选一，并且从 DSL 一路原样传递到代码生成（codegen）。

> **工具链：**使用 PTOAS v0.85 或更新版本。`toolchain/versions.env` 中的版本及 wheel
> 校验和固定了已发布、支持 A5 原生 `l2_hint` 属性的编译器；PyPTO 直接在每条搬运操作上发射这些属性。
> **在 A2/A3 上**，`BYPASS` 声明会变成 `pto.tload` 上的一个 `cache_policy`
> 属性，外加一个携带该设备 uncached 别名距离的 `offset` 操作数，由汇编器加到该条
> load 的源地址上。参见[codegen 发射什么](#codegen-发射什么)与[架构差异](#架构差异)。

## 按架构区分缓存策略

两种架构统一使用 `pl.CachePolicy`。枚举包含九个成员，其值为语义 ID，不能直接用作 ISA 编码。

A2/A3 的本地 Tile 加载支持 `DEFAULT=0` 和 `BYPASS=1`。BYPASS 将运行时取得的
无缓存别名偏移（nocache offset）加到本地加载地址上。对端窗口没有该偏移，
因此 `pld.tile.remote_load` 只支持 DEFAULT。存储操作也只支持 DEFAULT。

A5 支持以下六种模式，由后端按 load/store 方向转换成 PTO-ISA 编码。
A2/A3 拒绝这六种模式。为兼容已有调用，`CachePolicy.BYPASS` 读取在 A5 上仍映射到
NotAllocKeep；新 A5 代码应使用 `CachePolicy.NOT_ALLOC_KEEP`。
不指定 `cache` 时，两种架构都使用普通搬运；显式 DEFAULT 也可覆盖继承的作用域策略。

| CachePolicy | A5 load ISA 模式 | A5 store ISA 模式 |
| ----------- | ---------------- | ----------------- |
| NORMAL_FIRST_VICTIM | NormalFirstVictim (0) | NormalFirstVictim (0) |
| NORMAL_LAST_VICTIM | NormalLastVictim (1) | NormalLastVictim (1) |
| NORMAL_PERSISTENT | NormalPersistent (2) | NormalPersistent (2) |
| NOT_ALLOC_KEEP | NotAllocKeep (4) | 拒绝：仅支持 load |
| NOT_ALLOC_CLEAN | NotAllocClean (5) | NotAllocClean (4) |
| NOT_ALLOC_DROP | NotAllocDrop (6) | 拒绝：仅支持 load |

FirstVictim 倾向更早替换，LastVictim 倾向更晚替换；Persistent 使用驻留缓存行，
仍可以被其他驻留缓存行替换。非分配读取从 GM 获取数据：Keep 保持已有缓存行状态，
Clean 保留已有缓存行但标记为干净，后续淘汰无需回写，Drop 丢弃同地址已有缓存行。
store 仅提供 Clean 这一种非分配模式。

当前固定版本的 PTO-ISA 在 A5 Vec → GM 和 ACC → GM store 中都会传递
`l2Control`，包括 ReLU 和标量/向量量化 ACC 写回。两种路径均支持上表的四种
store 模式；KEEP/DROP 仍仅支持 load。

A2/A3 的 load DEFAULT/BYPASS 保留原实现：BYPASS 将运行时 nocache offset
传给 PTOAS，再调整对应 load 的源地址。A2/A3 的 store 只支持 DEFAULT；
新增六种策略在 A2/A3 上报错，不会静默近似成其他模式。

```python
# A2/A3 uses the runtime nocache address offset.
streamed = pl.load(x, [0, 0], [32, 32], cache=pl.CachePolicy.BYPASS)

# A5 selects a direction-specific ISA mode.
retained = pl.load(x, [0, 0], [32, 32], cache=pl.CachePolicy.NORMAL_PERSISTENT)
out = pl.store(retained, [0, 0], out, cache=pl.CachePolicy.NOT_ALLOC_CLEAN)
```

`cache=None` 不指定逐次 load 策略，因此仍可继承作用域策略；
显式 load 策略优先于 `pl.set_cache_policy`。
作用域接口接受同一枚举，仅控制读取，非分配策略要求张量在该作用域内只读。
store 由 `pl.store` 的参数控制，不继承作用域声明。
作用域读取策略会跟随 `pl.assemble` 和 `pl.store` 返回的 GM 目标句柄；
后续 load 显式指定的策略仍然优先。

在 A5 上，`pl.tile.load(..., prefetch=True)` 即使返回的 Tile 未被使用，也会保留
用于 L2 预取的搬运。调用方应指定 `target_memory=pl.Mem.Mat`，并显式选择
`NORMAL_FIRST_VICTIM`、`NORMAL_LAST_VICTIM` 或 `NORMAL_PERSISTENT` 作为
分配缓存行的策略。该操作发起常规的 GM 到 Mat 搬运，调用方需通过 MTE2
同步保证搬运已完成，再使用预取的数据。其他未使用的 load 仍可被死代码消除移除。

**接入方式：** IR 在 `cache` kwarg 中保存语义整数。A2/A3 保留 PTOAS 原有的
`cache_policy` 属性和运行时 offset 操作数。A5 在搬运操作本身携带按方向区分的可选原生属性：

```mlir
// Load: ISA encoding 5.
pto.tload ins(%src : !pto.partition_tensor_view<32x32xf32>) outs(%tile : !pto.tile_buf<vec, 32x32xf32>) {l2_hint = #pto.load_l2_hint<not_alloc_clean>}
// Store: ISA encoding 4.
pto.tstore ins(%tile : !pto.tile_buf<vec, 32x32xf32>) outs(%dst : !pto.partition_tensor_view<32x32xf32>) {l2_hint = #pto.store_l2_hint<not_alloc_clean>}
```

PTOAS 校验目标架构、搬运路径和属性类型，再由 EmitC lowering 直接生成
`TLOAD<TLoadL2Hint::...>` / `TSTORE<TStoreL2Hint::...>`。
未指定的属性保持缺省；显式 NORMAL_FIRST_VICTIM 保留值为零的属性。
store 的 phase、atomic、ReLU 和量化参数保持不变。单独调用 PTOAS、PyPTO 编译及调试
重编译因此具有相同语义，无需重写生成的 C++ 文本。

需要使用支持原生 `load_l2_hint` / `store_l2_hint` 的 PTOAS；旧版本会拒绝这些属性。
二进制 VPTO 编译单元中的显式 A5 模式目前由 PTOAS verifier 拒绝。
非默认策略保留 Tile 路线，强制 Buffer lowering 会拒绝尚不支持的搬运策略。

## CachePolicy 的书写面

| 书写面 | 粒度 | 写法 | 适用场景 |
| ------ | ---- | ---- | -------- |
| `pl.set_cache_policy(t, policy)` | 所在作用域（scope）内从 `t` 读取 tile 的操作 | `pl.at(...)` / `pl.spmd(...)` body 顶层的一条独立语句 | 张量编程 —— GM 读取是隐式的（`pl.matmul`、`pl.assemble`、切片），没有 load 调用可供标注 |
| `pl.load(..., cache=policy)` | 单次读取 | load 上的一个 kwarg | Tile 编程 —— 该次访问本来就由你显式写出 |
| `pld.tile.remote_load(..., cache=policy)` | 单次对端读取 | 仅限关键字 | 为对端窗口选择 A5 加载策略。A2/A3 只支持 DEFAULT。 |
| `pl.gather_row(..., cache=policy)` | 单次窗口读取 | 仅限关键字参数 | 直接写入 UB 或 L1 子窗口，为各次 GM 读取选择策略 |
| `pl.store(..., cache=policy)` | 单次写入 | store 上的一个 kwarg | 显式配置 A5 store 缓存策略 |
| `pl.tensor.read/write(..., cache=policy)` | 单个 GM 元素 | 标量访问上的关键字参数 | 在 A5 上用 `DEFAULT` 经过标量 DCache，用 `DCACHE_BYPASS` 绕过它 |

`pl.slice` / `tensor.slice` 刻意**不**提供 `cache=` kwarg：slice 计算的是地址描述符
（address descriptor），并不搬运数据。策略属于真正发起 GM 读取的那个 op。

### 作用域声明

```python
@pl.program
class Demo:
    @pl.function
    def main(self, a: pl.Tensor[[256, 128], pl.FP32], b: pl.Tensor[[128, 256], pl.FP32],
             out: pl.Out[pl.Tensor[[256, 256], pl.FP32]]) -> pl.Tensor[[256, 256], pl.FP32]:
        with pl.at(level=pl.Level.CORE_GROUP, name_hint="mm"):
            pl.set_cache_policy(b, pl.CachePolicy.BYPASS)     # every read of b streams
            c: pl.Tensor[[256, 256], pl.FP32] = pl.matmul(a, b, out_dtype=pl.FP32)
            out = pl.assemble(out, c, [0, 0])
        return out
```

### 单次访问的 kwarg

```python
tile = pl.load(x, [0, 0], [32, 32], cache=pl.CachePolicy.BYPASS)
```

## 契约

用于读取时，`CachePolicy.BYPASS` 对该张量断言了**两件**事：

| 断言 | 由谁保证 | 编译器是否检查？ |
| ---- | -------- | ---------------- |
| kernel 只是流式读取这些字节 —— 不存在值得缓存的复用 | 作者 | 否（这是性能层面的断言） |
| kernel 运行期间没有任何一方写这些字节 | 作者 | 部分检查 —— 见下文 |

BYPASS 仅用于 load：A2/A3 使用运行时 offset，A5 保留旧接口的 NotAllocKeep
映射。A5 store 应从支持的四种
CachePolicy store 模式中显式选择。

对同一批字节混用带缓存的写与 bypass 的读，是一个**一致性（coherency）缺陷**：两条通路
可能看到不同的数据。编译器无法跨任务、跨 rank 或跨 host 证明"不存在并发写者"，因此
一致性是作者的契约。这也正是该策略绝不作为默认值、也绝不由优化 pass 推断出来的原因。

所有非分配作用域声明（`BYPASS`、`NOT_ALLOC_KEEP`、`NOT_ALLOC_CLEAN` 和
`NOT_ALLOC_DROP`）都要求张量只读（`ParamDirection::In`）。对**本作用域自身会写**的张量
作此类声明，会在外提（outlining）阶段被拒绝（见[错误](#错误)）。作用域的参数方向
（param direction）已经记录它是否写入该张量。

## 优先级

一次 GM 读取的生效策略，按以下顺序取第一个命中的：

1. 它自己显式写出的 `cache=` kwarg，否则
2. 它所读参数对应的作用域声明，否则
3. `CachePolicy.DEFAULT`。

显式写法在**两个方向上**都优先 —— `cache=pl.CachePolicy.DEFAULT` 可以在一个 bypass
作用域内，把某一次访问单独放回缓存：

```python
with pl.at(level=pl.Level.CORE_GROUP):
    pl.set_cache_policy(b, pl.CachePolicy.BYPASS)
    hot = pl.load(b, [0, 0], [32, 32], cache=pl.CachePolicy.DEFAULT)  # cached anyway
    rest = pl.load(b, [32, 0], [32, 32])                              # BYPASS (declared)
```

显式 load 策略优先于作用域声明。对于其他访问，
body 中已经存在的 load（手写的，或由更早的 pass 产生的）与编译器合成的 load 适用同一
条规则：除非该 load 自己写了 `cache=`，否则声明对它生效。

## 声明可以写在哪里

`pl.set_cache_policy` 挂到*所在作用域*上，而 `ScopeStmt` 的 attrs（属性）在作用域开始
时就已固定。因此 parser 会预扫描作用域 body 的**顶层**语句，在解析 body 之前先把这些
标记（marker）提升（hoist）到作用域上。

| 位置 | 是否接受 | 原因 |
| ---- | -------- | ---- |
| `with pl.at(level=pl.Level.CORE_GROUP, ...):` 顶层 | 是 | 该作用域会成为设备 kernel，声明正是针对它的参数做解析 |
| `for i in pl.spmd(N):` / 内联 `with pl.spmd(N):` body 的顶层 | 是 | 挂到 body 被外提进入的 InCore 载体上 |
| `with pl.at(<非 CORE_GROUP level>):` 顶层（Hierarchy） | 语法上接受 | 会解析到该外提函数上；但目前没有任何 pass 把它下沉到 load（见[限制](#限制)） |
| *dispatch* 形态的 `with pl.spmd(N):` body（调用预先定义好的 kernel） | 否 | GM 读取发生在被调用者内部 —— 请在那里声明 |
| `pl.cluster(...)` / `pl.manual_scope()` / `pl.scope()` body | 否 | 这些作用域只做协同调度或选择依赖语义，本身不发起 GM 读取 |
| 作用域内嵌套在 `if` / `for` 里 | 否 | 有条件执行的声明是编译器无法校验的承诺 |
| 函数 body，但不在任何作用域内 | 否 | 没有可挂载的作用域 |

parser 还强制另外两条规则：

- **按 Var 身份跟踪，绝不按名字。** 声明指的是*作用域处*活跃的那个绑定，并跟随编译器
  识别的别名。重新绑定到不同 GM 存储会失去声明；`pl.store` 或 `pl.assemble` 返回的
  目标句柄保留相同存储时，也保留作用域读取策略，但声明不配置 store 本身。
- **必须是裸变量名、张量类型、且已绑定。** 属性 / 下标 / 调用表达式并不命名任何绑定；
  非张量绑定没有 GM 读取可管辖；在 body *内部*创建的张量不会被作用域捕获（capture）。

对同一个绑定重复声明属于冗余而非错误 —— 保留第一条，因此该 attr 始终是一组互不相同
的张量。

## 错误

| 消息（节选） | 抛出方 | 原因 |
| ------------ | ------ | ---- |
| `pl.set_cache_policy() must be a standalone statement directly inside a pl.at(...) / pl.spmd(...) scope body` | Parser（`ParserSyntaxError`） | 写在作用域之外，或嵌套在 `if` / `for` 内 |
| `pl.set_cache_policy() has nothing to attach to on this <Kind> scope` | Parser（`ParserSyntaxError`） | Spmd dispatch body、`pl.cluster` 或运行时作用域 |
| `pl.set_cache_policy() takes exactly two positional arguments (no keywords)` | Parser（`ParserSyntaxError`） | 元数不对，或使用了关键字形式 |
| `pl.set_cache_policy() first argument must be a bare variable name` | Parser（`ParserSyntaxError`） | `t.field`、`t[0]`、`f(t)` —— 没有可跟踪的绑定 |
| `pl.set_cache_policy() argument '<n>' is not defined at this point` | Parser（`ParserSyntaxError`） | 作用域起始处该名字尚未绑定 |
| `pl.set_cache_policy() argument '<n>' is not a tensor` | Parser（`ParserTypeError`） | 只有 GM 张量读取才有缓存策略 |
| `pl.set_cache_policy(...) references tensor '<n>', which is not captured by the scope body` | `OutlineIncoreScopes`（`CHECK_SPAN` → `ValueError`） | 作用域 body 既不读也不写该张量，因此它未被捕获，没有参数承载该策略 |
| `pl.set_cache_policy(<n>, CachePolicy.BYPASS) is not allowed on a tensor this scope writes (<dir>)` | `OutlineIncoreScopes`（`CHECK_SPAN` → `ValueError`） | 对同一 kernel 自己会写的字节做 bypass 读取，是一致性缺陷 |

外提阶段这两条拒绝属于**用户错误**，而非编译器 bug —— 所以用 `CHECK_SPAN`，它会附带
IR 源码位置。

## 载体链路

声明在下沉过程中三次更换载体（carrier）。每一跳都有其存在理由，彼此不可互换。

```text
pl.set_cache_policy(b, BYPASS)                 statement, consumed at parse
  -> ScopeStmt.attrs_["cache_policy_vars"]     parse .. pass 9   (Var identity)
  -> Function attr "cache_policy"              pass 9 .. pass 11 (param INDICES)
  -> tile.load or tile.gather_row "cache"      pass 11 .. codegen
  -> codegen: A2/A3 `cache_policy` or A5 `l2_hint` on each emitted `pto.tload`
```

| 跳 | 载体 | 负载类型 | 写入方 | 消费方 |
| -- | ---- | -------- | ------ | ------ |
| 1 | `ScopeStmt.attrs_[kAttrCachePolicyVars]` | `vector<pair<VarPtr, int>>` | DSL parser | [`OutlineIncoreScopes`](../passes/10-outline_incore_scopes.md)（pass 9） |
| 2 | `Function.attrs_[kAttrCachePolicyParams]` | `vector<pair<int32_t, int>>`，按索引排序 | pass 9 | [`ConvertTensorToTileOps`](../passes/13-convert_tensor_to_tile_ops.md)（pass 11） |
| 3 | `tile.load` / `tile.gather_row` 的 `cache` kwarg | `int`（`ir::CachePolicy`） | pass 11 | PTO codegen |

保证这条链路不出错的几点设计考量：

- **不放在 `TensorView` 的字段上。** 普通 kernel 参数根本没有 `tensor_view_`，在那里
  打策略会强行造出一个 TensorView —— 从而牵入严格的 `TensorViewCanonical` verifier；
  而且 [`MaterializeTensorStrides`](../passes/35-materialize_tensor_strides.md) 会通过
  一个位置参数构造函数重建该 view，会静默丢掉这个字段。
- **参数索引只在 pass 9..11 之间有效。** 二者之间只夹着 `OutlineClusterScopes`，它不会
  改动已外提 InCore 函数的参数列表。而下游的 pass *会*改：
  [`InjectGMPipeBuffer`](../passes/27-inject_gm_pipe_buffer.md) 与
  [`MaterializeDistTensorCtx`](../passes/53-materialize_dist_tensor_ctx.md) 追加参数，
  [`MaterializeValidShapeSymbols`](../passes/58-materialize_valid_shape_symbols.md)
  则在*前面插入*。这正是 pass 11 转换完成后必须擦除该 attr 的原因。
- **kwarg 是 `int` 而不是枚举。** 它沿用 `tile.store` 的 `atomic` kwarg 做法，因此
  序列化器、反序列化器、`structural_hash` 与 `structural_equal` 都无需新增枚举分支。
  出于同样的理由，`pl.CachePolicy` 绑定为可转 int（`nb::is_arithmetic`），DSL 直接
  传 `int(cache)`。
- **`cache` kwarg 能存活到流水线末端**，理由与 `target_memory` 相同 —— 它挂在 op 的
  kwargs 上，后续没有任何 pass 会重写它。

## 打印与往返

作用域 attr 打印为**标记语句**，而不是像 `no_dep_args=` / `dumps=` 那样的头部 kwarg，
因为语句才是 parser 接受的书写面：

```python
with pl.at(level=pl.Level.CORE_GROUP, name_hint="mm"):
    pl.set_cache_policy(b, pl.CachePolicy.BYPASS)
    ...
```

| 性质 | 行为 |
| ---- | ---- |
| 顺序 | 位置归一化 —— 无论作者原本把它们写在哪里，标记总是打印在最前面；parser 也会从 body 的任意位置把它们提升上来 |
| Spmd 内联形态 | 从嵌套的 InCore 载体打印 —— 它的 `pl.at(...)` 头部被 Spmd printer 内联掉了 |
| 其余为空的作用域 | 只含一条声明的作用域打印该标记，而不是 `pass` |
| 函数 attr（`cache_policy`） | 打印为 `(索引, 策略)` 元组列表，因此在 pass 9 与 pass 11 之间 —— 它唯一存在的窗口 —— 抓取的 pass dump 可以重新解析 |

## codegen 发射什么

在 A2/A3 上，一次 `BYPASS` 读取会变成发射出的那条 load 上的一个属性，外加一个操作数 —— 从张量地址
到同一批字节的 uncached 别名之间的距离：

```mlir
func.func @main(%arg0: !pto.ptr<f32>, %arg1: !pto.ptr<f32>,
                %__pypto_l2_cache_offset: i64) {
  ...
  pto.tload ins(%b__ssa_v0_pview : !pto.partition_tensor_view<256x256xf32>)
            outs(%b__ssa_v0_mat  : !pto.tile_buf<loc=mat, ...>)
            {cache_policy = #pto.load_cache_policy<l2_bypass>}
            offset = %__pypto_l2_cache_offset : i64
```

只有属性本身并不移动地址：PTOAS 只对同时声明了 `l2_bypass` 的 load 施加该 offset，
而没有 offset 的声明会编译成普通的带缓存 load。二者合在一起才构成绕过 L2 —— 也正因
如此，真正让这个特性落地的是 offset 而不是属性，而[只有 a2a3 才有这个 offset](#架构差异)。

### offset 从哪里来

A2/A3 把每个 GM 页映射两次 —— 一次带缓存，一次不带 —— 对 uncached 别名发起的 load
不会在 L2 中分配。两个映射之间的距离是只有驱动才知道的逐设备取值
（`rtGetL2CacheOffset`），因此它不能在编译器里写成常量：本机报告 `0x80000000000`，
而 pto-isa 注释中写的是 `0x100000000000`。

simpler 每个 Worker 查询一次，并把它带到每个核的 `GlobalContext`，incore kernel 通过
`get_l2_cache_offset(args)` 读取（simpler PR #2323）。生成的 kernel wrapper 在入口处
**只读一次** —— 该值在一次 dispatch 内不会变化，逐 load 读取等于为一个常量反复走 GM
—— 然后通过合成参数 `%__pypto_l2_cache_offset` 向下传递：

```cpp
extern "C" __aicore__ void kernel_entry(__gm__ int64_t* args) {
    // ... tensor unpacking ...
    uint64_t __pypto_l2_cache_offset = get_l2_cache_offset(args);
    main(a__ssa_v0, b__ssa_v0, out__ssa_v0, __pypto_l2_cache_offset);
}
```

PTOAS >= v0.64 会把这一对变成对源描述符**副本**的地址运算 —— 因此同一张量的其它 load
仍使用带缓存的地址 —— 随后发出一条普通 `TLOAD`：

```diff
-  TLOAD(v45, v50);
+  __gm__ uint8_t* v51 = reinterpret_cast<__gm__ uint8_t*>(PTOAS__GLOBAL_TENSOR_DATA(v50));
+  __gm__ float* v52 = (__gm__ float*) (v51 + v5);
+  GlobalTensor<float, ...> v53(nullptr);
+  v53 = v50;
+  TASSIGN(v53, v52);
+  TLOAD(v45, v53);
```

0 是合法取值而非失败：不提供别名的 a2a3 设备返回 0，`addr + 0` 就是原地址，此时该声明
损失的是带宽而不是正确性。模拟器天然属于这种情况。注意这是**设备**返回 0，与"该架构
根本没有别名"不同 —— 后者压根不会拿到 offset 操作数。

这次发射有五条性质值得写明，因为每一条都在
`tests/ut/codegen/test_cache_policy_codegen.py` 中有对应断言（参数顺序在
`tests/ut/codegen/test_prefetch_codegen.py`）：

| 性质 | 原因 |
| ---- | ---- |
| `CachePolicy.DEFAULT` **什么都不发射** | 未声明策略的 kernel 保持本特性出现之前的 PTO 形态，因此属性、操作数与参数就是两个在其余方面完全相同的 kernel 之间唯一的差异 |
| 该属性按 **load** 发射，而不是按张量 | 它是指令的性质；若两条 load 只有第一条带 hint，第二条仍会在 L2 中分配（被取代的 `[CacheBypassUnsupported]` 诊断刻意是"每张量一次"—— 粒度正好相反） |
| offset 参数**每个 kernel 只追加一次** | 一个运行时取值服务于全部绕过缓存的 load，入口处读一次即可 |
| 它与 MX 的 `layout` 合并进**同一个**属性字典且排在其后，操作数则跟在字典之后 | PTOAS 要求所有存在的属性在同一个字典里；把 `layout` 留在前面可使未声明策略的 MX load 保持逐字节一致 |
| A5 使用 ISA hint，不使用 offset | 后端选择指令的缓存控制模式 |

### 架构差异

双重映射是 a2a3 的属性，建立在它之上的一切也都是：

| 目标 | 当前一条 `BYPASS` 声明的实际效果 |
| ---- | -------------------------------- |
| a2a3 设备 | load 对 uncached 别名发起，即 `addr + get_l2_cache_offset(args)`。这正是该特性存在的场景 |
| 无别名的 a2a3 设备 | 驱动返回 `0`，`addr + 0` 即原地址，读取照常带缓存 —— 结果正确，只是少了一项优化。模拟器天然如此 |
| a5 | 旧 BYPASS 读取映射到 ISA NotAllocKeep；新代码使用 CachePolicy.NOT_ALLOC_KEEP |

A5 使用 CachePolicy 接口，由后端转换为 ISA 缓存控制模式。

### 更旧的汇编器

发射本身是无条件的 —— `offset` 是 v0.64 新增的，更旧的汇编器会在 `pto.tload`
的校验处拒绝它。实际上走不到那一步：在汇编第一个 `.pto` 之前，codegen 会运行
`ptoas --version`，拒绝任何比本仓库所固定 `PTOAS_VERSION` 更旧的汇编器，报错中同时给出两个版本。

### 限制

- 只有 **InCore** kernel 的 load 会接收该声明：把 GM 读取变成 `tile.load` 或 `tile.gather_row` 的是
  `ConvertTensorToTileOps`，而它变换的是 InCore 函数。请把策略声明在会成为设备 kernel
  的那个作用域上（`CORE_GROUP` 的 `pl.at`，或 `pl.spmd` 内联 body）。
- 作用域声明管辖的是**读**；A5 的 store 使用显式参数。所有非分配作用域策略都要求张量
  只读。

## 实现位置索引

| 层次 | 文件 |
| ---- | ---- |
| 枚举、attr key | `include/pypto/ir/expr.h`（`CachePolicy`、`kAttrCachePolicyVars`、`kAttrCachePolicyParams`） |
| Op 注册 | `src/ir/op/tile_ops/memory.cpp`, `src/ir/op/tile_ops/paged_gather.cpp`, `src/ir/op/tensor_ops/paged_gather.cpp` |
| DSL | `python/pypto/language/op/tensor_ops.py`（`set_cache_policy`）、`python/pypto/language/op/_tile_memory.py`（`load(cache=...)`, `gather_row(cache=...)`） |
| Parser | `python/pypto/language/parser/ast_parser.py`（标记提升 + 各项拒绝） |
| 外提 | `src/ir/transforms/utils/scope_outline_utils.cpp` |
| 下沉 | `src/ir/transforms/tensor_to_tile/incore_conversion.cpp` |
| Printer | `src/ir/transforms/python_printer_stmt.cpp`（`PrintScopeCachePolicyStmts`） |
| Codegen | `src/backend/ascend/pto_ops_memory.cpp` (`GetLoadAttributes`), `src/backend/ascend/pto_ops_datamove.cpp` (`MakeGatherRowCodegenPTO`) |
| 合成参数 | `src/backend/ascend/ascend_kernel_abi.cpp` (`uses_l2_cache_offset`), `src/codegen/pto/pto_codegen.cpp` |
| Kernel wrapper | `python/pypto/backend/pto_backend.py`（`_uses_l2_cache_offset`、`_generate_kernel_wrapper`） |
| 运行时读取入口 | `runtime/src/a2a3/runtime/*/common/intrinsic.h`（`get_l2_cache_offset`）、`runtime/docs/l2-cache-bypass.md` |

## 在 A5 上绕过标量 DCache

标量 GM 访问指定 `cache=pl.CachePolicy.DCACHE_BYPASS` 时，读操作生成 `pto.ld_dev`，写操作生成 `pto.st_dev`。
省略 `cache` 或指定 `CachePolicy.DEFAULT` 时，分别生成 `pto.load` 和 `pto.store`。这两条设备指令不指定 L2 策略。跨核轮询仍需显式保证访存顺序。

普通读可能在 DCache 中留下副本。旁路写同一元素会更新 GM，但缓存副本可能仍是旧值。
[InsertCommFence](../passes/57-insert_comm_fence.md) 在降级后的单个 kernel 内检查这一序列。
若同一核随后通过缓存再次读取该元素，编译器会报错。仅加 fence 无法使缓存副本失效。

核内私有数据可统一使用普通读写。共享标志可统一使用旁路读写，并用 GM fence 保证有依赖的访存顺序。
混用两种策略时，对于 `a[i]`，检查器认可 `pl.system.cacheinvalid(a, [1], [i])` 后接
`pl.system.fence()`，也认可全缓存失效后接 fence。定点失效请指定同一地址。区域失效只作用于
起始地址所在的缓存行，而张量基址可能未按缓存行对齐。

在 AIC 和 AIV kernel 中，`pl.tensor.read(tensor, indices, cache=pl.CachePolicy.DCACHE_BYPASS)` 从 GM 读取一个元素，
返回与元素同类型的标量。`pl.tensor.write(tensor, indices, value, cache=pl.CachePolicy.DCACHE_BYPASS)` 写入一个元素，
返回与目标张量共享存储的张量。两者都支持 8、16、32、64 位有符号和无符号整数。
一维张量可直接传单个下标，多维张量按维度传入坐标。

混合 kernel 中，请在显式 `pl.split_aiv` 区域发布标志，或将写操作放入 AIC 或 AIV 函数。
若把标志写入复制到两种核上，数据可能会提前发布。

每次访问都会绕过发起核的标量数据缓存（DCache）。生产者应保证数据写入先于就绪标志的发布，
消费者应保证观察到就绪标志后再读取数据。下例对数据和标志均使用标量设备访存。
启动前将标志置零，并将生产者和消费者调度到不同的核。

```python
@pl.jit.incore(level=pl.Level.AIC)
def publish(payload: pl.Tensor[[1], pl.INT32], flag: pl.Tensor[[1], pl.INT32]):
    pl.tensor.write(payload, 0, 42, cache=pl.CachePolicy.DCACHE_BYPASS)
    pl.system.fence()
    pl.tensor.write(flag, 0, 1, cache=pl.CachePolicy.DCACHE_BYPASS)


@pl.jit.incore(level=pl.Level.AIV)
def consume(payload: pl.Tensor[[1], pl.INT32], flag: pl.Tensor[[1], pl.INT32], out: pl.Tensor[[1], pl.INT32]):
    ready = pl.tensor.read(flag, 0, cache=pl.CachePolicy.DCACHE_BYPASS)
    while ready == 0:
        ready = pl.tensor.read(flag, 0, cache=pl.CachePolicy.DCACHE_BYPASS)
    pl.system.fence()
    value = pl.tensor.read(payload, 0, cache=pl.CachePolicy.DCACHE_BYPASS)
    pl.tensor.write(out, 0, value, cache=pl.CachePolicy.DCACHE_BYPASS)
```

EmitC 生成 kernel 入口、循环和 fence。每次指定旁路策略的读写都调用一个带类型的设备函数，传入 GM 指针和元素偏移。
写操作还传入要写的值，读操作则将标量返回给调用方。
PTOAS 将设备函数中的 `pto.ld_dev` 或 `pto.st_dev` 降到 LLVM，Bisheng 编译后与 EmitC 调用方链接。

## 另请参阅

- [语句与控制流](01-statements.md) —— 作用域形态，以及其它解析期标记
  （`pl.dump_tag`、`pl.static_assert`）。
- [OutlineIncoreScopes](../passes/10-outline_incore_scopes.md) —— 第 1 跳 → 第 2 跳。
- [ConvertTensorToTileOps](../passes/13-convert_tensor_to_tile_ops.md) —— 第 2 跳 → 第 3 跳。
