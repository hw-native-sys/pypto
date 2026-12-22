# 语言

编译器视角下的 Python DSL。

| 页面 | 内容 |
| ---- | ---- |
| [Python IR 语法规范](00-python_syntax.md) | 模块结构、类型系统、表达式 —— 规范的入口页 |
| [语句与控制流](01-statements.md) | 赋值、if/for/while、作用域上下文管理器、yield、编译期指令、SSA phi 节点 |
| [手工依赖原语](02-manual_dependencies.md) | `pl.manual_scope`、显式 `deps=` 边、调度谓词、array-carry fence |
| [函数与程序结构](03-functions.md) | 函数类型、参数方向、跨模块复用、打印 IR |
| [集成手写 C++ Kernel](04-external-kernels.md) | 从 PyPTO 程序中调用已有的手写 C++ InCore kernel |
| [GM 缓存访问策略与 L2 Hint](05-cache-policy.md) | 作用域声明与单次搬运的 `cache=` 控制：统一使用 `CachePolicy` 选择 A2/A3 运行时别名或 A5 模式 |
| [RFC 4023 共享 L1 Tile 视图](08-shared-mat-views.md) | 别名规则和 W13 验收用例 |

## 另请参阅

- [IR Parser](../ir/07-parser.md) —— 该语法如何变成 IR。
- [语言指南](../../user/language/index.md) —— 从用户视角看同一门语言。

- [寄存器操作](06-register-operations.md)：P0 schema、隐式捕获、区域归属和 Builder 构造；
  VF 后端发射需要 PR3。

- [内部外部 kernel 契约](07-external-kernel-contract.md)：v1 接口与 IR 语义原型。

## 暂存值契约

`language.facade` 定义现有 DSL 包装器的封闭集合。`language.protocol` 定义结构化
追踪钩子和显式 `TraceContext`，将 IR 发射委托给现有 IR builder，将绑定状态交给
frame 管理。这些是 tracing 前端的内部依赖契约；导入模块不会启用 tracing 入口，
也不会改变 AST 解析。

值识别接受 facade 实例以及具有 `__trace_iter__` 或 `__trace_enter__` 钩子的对象。
注解识别接受 facade 实例、`pl.Reg[...]` 生成的 `ir.RegType` 以及无参数 facade 类型的裸类；
仅通过追踪钩子识别的对象不是注解。这种分类不会推断或转换 IR 类型，
识别为注解不代表可以用作运行时操作数。当前 `Tuple` facade 在运行时 tuple 支持
落地前仍然只用于注解。

具体 tracing frame 及其使用方将分别引入。frame 的静态类型暂时保持不透明
（`Any`）；协议明确运行时委托契约，对具体 frame 的静态符合性检查留待后续实现。
