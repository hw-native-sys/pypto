---
hide:
  - footer
---

# 扩展与调用约定

[128 × 128 加法](../entry-points.md)用 `pl.add` 已经能表达。什么时候才需要多写代码？先看你要控制哪一部分。

| 需求 | 入口 | 看生成目录里的什么 |
| ---- | ---- | ------------------ |
| 自己决定一次处理多少个元素、哪些位置写回 | [向量函数 VF](#向量函数-vf) | `vpto/` 中的寄存器操作和掩码 |
| 每个线程自己算下标、判断边界 | [SIMT](#simt-降级) | `manifest.json` 中的 `simt` 辅助函数 |
| 已经有调好的 C++ 实现 | [外部核函数](#外部核函数) | `kernel_config.py` 中登记的源码路径 |

前两种写法都在核函数内部增加辅助函数。编排仍然提交外层核函数，辅助函数不单独排队。这两节讲的是昇腾 A5 的原生执行路径，A2/A3 模拟器和 `a5sim` 都不能执行这里的设备目标文件。目标检查见 [`validate_target`](../../../../python/pypto/runtime/_vpto.py)。

## 向量函数 VF

把加法改成 `(x + y) * y`。如果中间的和只用一次，可以让它留在向量寄存器中，直接交给乘法。[寄存器示例](../../../../examples/a5/01_register_add_mul.py)先把三个 Tile 变成长度为 1,024 的一维视图，接着执行这段代码。

```python
with pl.reg_scope():
    for chunk in pl.hardware_loop(16):
        x = pl.reg.load(a, offset=chunk * 64, lanes=64)
        y = pl.reg.load(b, offset=chunk * 64, lanes=64)
        summed = pl.reg.add(x, y)
        product = pl.reg.mul(summed, y)
        mask = pl.reg.full_mask(lanes=64)
        _stored = pl.reg.store(c, offset=chunk * 64, value=product, mask=mask)
```

每轮读 64 个 FP32 元素。第 0 轮处理第 0–63 个，第 15 轮处理第 960–1023 个。这里正好分完，所以全掩码可以写回全部 64 个结果。若 `x` 是 2、`y` 是 3，对应位置应得到 15。若只有 65 个元素有效，第二轮只应写一个位置，参考[带有效长度的加法](../../../../examples/a5/07_vf_emitc_vpto.py)里按 `index < n` 构造掩码的做法。

第一个脚本只生成代码。准备好 A5 工具链后，从仓库根目录执行 `python examples/a5/01_register_add_mul.py --save-kernels-dir build/reg-add-mul`。编译器会把 `pl.reg_scope()` 提取成向量函数（VF）。在 `vpto/<kernel>/manifest.json` 中找 `kind` 为 `vf` 的记录，沿 `source` 看辅助函数，再在 `kernel_config.py` 中核对所属核函数的 `vpto_sources`。看到脚本打印 `codegen only` 表示代码已生成，数值还没有验证。

[寄存器作用域](../language/07-reg-scope.md)解释如何写向量代码。[VF 接入说明](../../dev/codegen/03-vpto-vf-integration.md)和 [VF 生成器](../../../../src/codegen/pto/vf_codegen.cpp)展示了 PyPTO 如何拆出辅助函数、PTOAS 如何产生设备目标文件。

## SIMT 降级

[跨步复制示例](../../../../examples/a5/04_simt_strided_copy.py)要把一块数据从有行间距的输入视图复制到另一个视图中。每个线程有自己的编号。下面节选 `pl.simt_scope` 内的复制逻辑，省略了读取线程坐标和写诊断标记的代码。

```python
linear = x + nx * (y + ny * z)
threads = nx * ny * nz
for i in pl.range(linear, valid, threads):
    row = i // 256
    col = i % 256
    value = pl.simt.load(src, (row, col))
    pl.simt.store(dst, (row, col), value)
```

默认线程块是 `8 × 4 × 8`，一共有 256 个线程。若 `valid = 257`，编号 0 的线程复制位置 0 和 256，也就是第 0 行和第 1 行的第一列。编号 1 的线程只复制位置 1。检查最后一个元素是否丢失时，先用这个例子算一遍循环边界。

编译器把这段逻辑提取到 `FunctionType.SIMT` 函数里，原位置留下 `SimtLaunchStmt`。生成目录里可以找到 `kind` 为 `simt` 的记录。若首行正确、后面每行都错位，要区分公式里的逻辑列数 256 和相邻两行在内存里的实际间距。完整示例的源张量每行有 288 列，目标张量每行有 320 列。

详见 [SIMT 作用域](../language/08-simt-scope.md)、[支持的降级范围](../../dev/codegen/05-simt-lowering.md)和 [SIMT 生成器](../../../../src/codegen/pto/simt_codegen.cpp)。

## 外部核函数

假设已经有一份能执行上述 128 × 128 加法的向量核源码 `kernels/add.cpp`，它导出下面介绍的 `kernel_entry`。以下片段只展示 Python 如何接入它，需要先准备真实的 C++ 文件。相对路径从声明所在的 Python 文件算起。

```python
import pypto.language as pl


@pl.jit.extern(core_type="aiv", source="kernels/add.cpp")
def add_cpp(
    a: pl.Tensor[[128, 128], pl.FP32],
    b: pl.Tensor[[128, 128], pl.FP32],
    out: pl.Out[pl.Tensor[[128, 128], pl.FP32]],
) -> pl.Tensor[[128, 128], pl.FP32]: ...


@pl.jit
def add(a: pl.Tensor, b: pl.Tensor, out: pl.Out[pl.Tensor]):
    out = add_cpp(a, b, out)
    return out
```

`...` 只声明参数和返回值。PyPTO 为 `add` 生成编排代码，核内实现直接使用现有文件。打开 `kernel_config.py`，检查该记录的 `external` 是否为 `True`，再看 `source` 是否指向原始文件。引用原路径可以保留相对 `#include` 的关系。换机器后如果编译器找不到头文件，要检查源码树和 `include_dirs`。

[手写核函数接入](../../dev/language/04-external-kernels.md)也列出了 `@pl.program` 的写法。路径解析见 [JIT 装饰器](../../../../python/pypto/jit/decorator.py)，文件引用方式见[外部核函数测试](../../../../tests/ut/codegen/test_external_kernel.py)。接入其他 DSL 时另见[外部核函数契约](../../dev/language/07-external-kernel-contract.md)。

## 核函数 ABI

调用方和核函数必须约好入口名、参数顺序和每个参数的含义。这套约定叫二进制接口（ABI）。在[核函数封装](cg-incore.md#核函数封装)中，`kernel_entry(__gm__ int64_t* args)` 从参数表里拆出张量和标量。

有个容易看错的地方。[带标量加法的例子](../../../../examples/orchestration/02_vector_dag.py)把常数写在第二个位置。下图表示普通向量核入口看到的参数槽位，最后一行列的是解码后的值。

```text
kernel_add_scalar_128(c, 1.0, d)

args[0]    Tensor*    c
args[1]    Tensor*    d
args[2]    FP32       1.0
```

张量描述符排在前面，标量排在后面。所以 `args[1]` 是输出 `d` 的描述符，`1.0` 的位表示在 `args[2]` 中。手写 C++ 如果按 Python 的排列直接读槽位，就会把两者读反。反过来，调用 Python 函数时仍然按它的签名传参。

带分片的核函数还可能需要块编号等信息。对照[昇腾 ABI 说明](../../dev/backend/00-backend_handler.md)和 [`AnalyzeAscendKernelAbi`](../../../../src/backend/ascend/ascend_kernel_abi.cpp)判断额外参数，再检查[封装器](../../../../python/pypto/backend/pto_backend.py)里的 `_generate_arg_unpacking`。

---

[上一页 编译产物](cg-artifacts.md) · [架构图](../../index.md) · [下一页 编译管理](build.md)
