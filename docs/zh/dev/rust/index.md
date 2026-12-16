# Rust 前端

与 Python 路径并行的一条通往 PTO 发射（emission）的 Rust 路径。本章只记录当前
代码树中已有的内容。命令行工具、基准语料库（benchmark corpora）和服务工具
（serving utility）的章节，随实现它们的 PR 一起加入——在 crate 尚不存在时就先写
文档，只会产出跑不起来的命令和指向空处的链接。

## 当前已有的内容

一个 workspace，`rust/`，一个成员：

| Crate | 是什么 |
| ----- | ------ |
| `crates/pto_ir` | 带类型的 PTO 发射核心：操作数类型、带检查的算子构造函数、chunk 循环模型，以及渲染器 |

```text
rust/
├── Cargo.toml              # workspace; members grow one per follow-up PR
├── rust-toolchain.toml     # stable, pinned
└── crates/pto_ir/
    ├── Cargo.toml
    └── src/lib.rs
```

## 为什么要一个带类型的核心

PTO 发射器构造的是 `Vec<String>`，于是类型系统在边界处就停住了，每一条语义不变式
（semantic invariant）都只能靠人工复查，或者靠一道事后把发射出的文本读回来的闸门。
一个边界算错的 chunk 循环就是这样进入发布的：它是字符串，它能解析，而没有任何东西
问过它是否覆盖了自己的宽度。

`pto_ir` 持有**无法被构造成违规状态**的值，外加一个渲染器，产出与字符串发射器已经
在写的相同文本。渲染器刻意做到逐字节一致，这样一个被改写过的站点在被信任之前，
可以先被证明等价。

## 构建与测试

stable Rust 就够了——不需要 nightly、LLVM、MLIR 绑定，也没有第三方依赖。

```sh
cd rust
cargo build                 # the library
cargo test                  # the unit tests
cargo clippy --all-targets
cargo fmt --check
```

本机资源上限 `PYPTO_BUILD_JOBS` 在这里同样适用：

```sh
source .claude/skills/testing/load-env.sh
cargo build --jobs "$PYPTO_BUILD_JOBS"
```

目前还没有安装脚本，因为这个 workspace 没有任何可执行目标（binary target）。
它会随第一个命令行 crate 一起到来。

## 使用这个 crate

### covering 与它上面的循环

`Covering` 会拒绝一个无法整齐铺满其宽度的分块，于是促成这个 crate 的那个缺陷
根本无法被构造出来：

```rust
use pto_ir::{ChunkLoop, Covering};

let covering = Covering::new(8192, 4096).expect("4096 tiles 8192");
assert_eq!(covering.iters(), 2);
assert_eq!(covering.offset(1), 4096);

let lines = ChunkLoop::new(covering).wrap(&["%x = pto.tload".to_string()]);
```

`Covering::new(8192, 5000)` 返回 `None`：5000 铺不满 8192，而这个模型里没有
"最后一块不满"的情形。

### 操作数类型

`Ty::Tile` 携带自己的 extent，因为 extent 不匹配正是文本发射器会搞错的地方——
一个按某个宽度分配、却在算子里按另一个宽度拼写的 tile，在文本层面类型检查通过，
到 IR 才失败。`Ty::Raw` 是给带类型模型尚未覆盖的拼写留的、显式的逃生口，这样
未建模的面积始终是可数的。

```rust
use pto_ir::{Ty, Value, compatible};

let t = Ty::tile(1, 4096, "f32");
let v = Value::new("%x", t.clone());

// Physical extents, then the logical ones a padded tile declares.
assert_eq!(t.shape(), Some((1, 4096)));
assert_eq!(t.logical_shape(), Some((1, 4096)));
```

`logical_shape` 在 `v_row=` / `v_col=` 存在时读它们，缺失时读分配 extent。而一个
存在但**动态**的字段——`v_col=?`，即运行时才确定的 extent——读作"未知"而不是回退，
这样一个真实宽度要到设备上才定下来的 tile，就不会与一个静态 tile 比较为相等。
此时 `compatible` 回退到结构相等，这是在拿不到运行时取值的情况下唯一保守的答案。

### 带检查的构造函数

每个算子构造函数都申明它的操作数必须满足的关系，不满足时返回带原因的 `Err`。

| 构造函数 | 它强制的关系 |
| -------- | ------------ |
| `Binary::new` | 三个操作数彼此 compatible；`tdiv` 还要求物理形状相等，且 dtype 属于 {i16, i32, f16, f32} |
| `Unary::new`、`Scalar::new` | 源与目的 compatible |
| `Reduce::new` | 目的保持行数且只有一列；源的 valid 区域在两个轴上都非空；scratch 是 tile，且每个物理维度都不小于源；三个操作数共用一种元素类型，`trowmin` 的源 dtype 还须属于 {i16, i32, f16, f32} |
| `Store::new` | view 恰好等于 tile，或其中一个 extent 是 tile 向上补齐到 16 块、另一个与 tile 相等；元素类型必须一致，但累加器源例外：无缩放的 fix-pipe 回写允许同 dtype，或 f32 写入 f16/bf16 |

```rust
use pto_ir::{Reduce, Ty, Value};

let src = Value::new("%a", Ty::tile(1, 7168, "f32"));
let tmp = Value::new("%t", Ty::tile(1, 7168, "f32"));
let dst = Value::new("%d", Ty::tile(1, 1, "f32"));
let op = Reduce::new("pto.trowsum", src, tmp, dst).expect("a well-formed row sum");
println!("{}", op.render());

// Refused: the scratch must cover the source. An undersized one compiles and is
// silently wrong on device, which is why the IR rejects it too.
let bad = Reduce::new(
    "pto.trowsum",
    Value::new("%a", Ty::tile(1, 64, "f32")),
    Value::new("%t", Ty::tile(1, 1, "f32")),
    Value::new("%d", Ty::tile(1, 1, "f32")),
);
assert!(bad.is_err());
```

scratch 与 dtype 规则对应 `src/ir/op/tile_ops/reduction.cpp` 中的
`DeduceTileRowReductionType`，那里才是事实来源：行归约的 scratch 必须是同 dtype
且不小于输入的 tile，而结果携带输入的元素类型。

## 改写一个调用点

三步，每一步都是先做错了才学会的：

1. **先渲染，比字节。** 在现有字符串发射的旁边构造带类型的值，断言两段文本相等。
   渲染器存在的意义就是让这个比较成为可能。
2. **然后才删字符串。** 不要更早——一次同时改掉文本和结构的改写无法二分定位。
3. **把对照做成语义的。** 要证明一个检查是活的，就去破坏 `v_col`、`rows` 或
   `dtype`，看构造是否失败。一个没有任何破坏能触发的检查是惰性的——这正是那个对
   所有 raw 类型都返回 `None` 的 dtype 比较长期未被发现的原因。
