# 代码生成

经过编译变换，[加法示例](../../user/02-quickstart.md)里的 `out[:] = pl.add(a, b)` 在 IR 中分成了两部分，一处调用和从 `CORE_GROUP` 区域提取出的核函数。
PyPTO 把调用写成 [C++ 编排代码](01-orchestration_codegen.md)，负责提交加法任务，传入 `a`、`b` 和 `out`。
PyPTO 还会为核函数生成 [PTO 代码](00-pto_codegen.md)，负责读入两个数据块、逐元素相加，再写回 `out`。
在这个例子里，PTOAS 把核内代码转成 C++，PyPTO 再为它补上[运行时](../../user/execution/01-run.md)调用的入口。

| 页面 | 内容 |
| ---- | ---- |
| [PTO Codegen](00-pto_codegen.md) | 从 PyPTO IR 生成 PTO-ISA 方言的 MLIR |
| [分块 Tile 尺寸校验](07-boxed-tile-extents.md) | 物理 tile 维度的分配网格校验与诊断 |
| [编排代码生成](01-orchestration_codegen.md) | 生成向运行时 Simpler 提交任务的 C++ 代码 |
| [PTO 内核包装器生成](02-kernel_wrapper.md) | 将 ptoas 生成的内核连接到运行时派发 |
| [EmitC 与 VPTO VF 执行接入](03-vpto-vf-integration.md) | 独立 VF helper、同步契约与 A5 常驻执行 |
| [原生 SIMT runtime 验证](04-simt-native-validation.md) | P0 GM-copy ABI、链接设备产物与 A5 常驻执行验收 |
| [SIMT lowering 与执行](05-simt-lowering.md) | P3 显式 IR、GM/UB 寻址、同步及 A5 验收 |

## 另请参阅

- [Passes](../passes/index.md) —— codegen 运行前必须成立的全部前提。
- [PTO ISA 参考](../../reference/index.md) —— 生成代码所使用的指令语义。
- [PTOAS 算子状态矩阵](../ptoas-op-status.md) —— 可供发射的 PTOAS 算子范围。

任务 11.7 的新增接口与剩余限制参见 [SIMT 接口覆盖](06-simt-interface-coverage.md)。
