# Rust Frontend

A Rust path into PTO emission, alongside the Python one. This chapter documents
what is in the tree today. Sections for the command-line tools, the benchmark
corpora and the serving utility arrive with the pull requests that implement
them — documenting a tool before its crate exists produces commands that cannot
run and links that go nowhere.

## What exists today

One workspace, `rust/`, with one member:

| Crate | What it is |
| ----- | ---------- |
| `crates/pto_ir` | A typed PTO emission core: operand types, checked op constructors, a chunk-loop model, and a renderer |

```text
rust/
├── Cargo.toml              # workspace; members grow one per follow-up PR
├── rust-toolchain.toml     # stable, pinned
└── crates/pto_ir/
    ├── Cargo.toml
    └── src/lib.rs
```

## Why a typed core

The PTO emitter builds `Vec<String>`, so the type system stops at the boundary
and every semantic invariant has to be re-checked by hand, or by a gate that
reads the emitted text back afterwards. That is how a chunk loop with the wrong
bounds shipped: it was a string, it parsed, and nothing asked whether it covered
its width.

`pto_ir` holds values that cannot be constructed in a violating state, plus a
renderer producing the same text the string emitter already writes. The renderer
is byte-for-byte identical on purpose, so a converted site can be proved
equivalent before it is trusted.

## Building and testing

Stable Rust is enough — no nightly, no LLVM, no MLIR bindings, no third-party
dependencies.

```sh
cd rust
cargo build                 # the library
cargo test                  # the unit tests
cargo clippy --all-targets
cargo fmt --check
```

`PYPTO_BUILD_JOBS` from the machine-local limits applies here as elsewhere:

```sh
source .claude/skills/testing/load-env.sh
cargo build --jobs "$PYPTO_BUILD_JOBS"
```

There is no installer yet, because the workspace has no binary targets. It
arrives with the first command-line crate.

## Using the crate

### A covering, and the loop over it

`Covering` refuses a chunking that does not tile its width, so the defect that
motivated the crate cannot be built:

```rust
use pto_ir::{ChunkLoop, Covering};

let covering = Covering::new(8192, 4096).expect("4096 tiles 8192");
assert_eq!(covering.iters(), 2);
assert_eq!(covering.offset(1), 4096);

let lines = ChunkLoop::new(covering).wrap(&["%x = pto.tload".to_string()]);
```

`Covering::new(8192, 5000)` returns `None`: five thousand does not tile eight
thousand one hundred and ninety-two, and there is no partial last chunk in this
model.

### Operand types

`Ty::Tile` carries its extents, because mismatched extents are what the text
emitter got wrong — a tile allocated at one width and spelled in an op at
another type-checks in text and fails in the IR. `Ty::Raw` is an explicit escape
hatch for spellings the typed model does not cover yet, so the unmodelled
surface stays countable.

```rust
use pto_ir::{Ty, Value, compatible};

let t = Ty::tile(1, 4096, "f32");
let v = Value::new("%x", t.clone());

// Physical extents, then the logical ones a padded tile declares.
assert_eq!(t.shape(), Some((1, 4096)));
assert_eq!(t.logical_shape(), Some((1, 4096)));
```

`logical_shape` reads `v_row=` / `v_col=` when present and the allocation
extents when they are absent. A field that is present but **dynamic** —
`v_col=?`, an extent chosen at runtime — reads as unknown rather than falling
back, so a tile whose real width is decided on device cannot compare equal to a
static one. `compatible` then falls back to structural equality, which is the
only conservative answer available without the runtime value.

### Checked constructors

Each op constructor states the relation its operands must satisfy and returns
`Err` with the reason when they do not.

| Constructor | The relation it enforces |
| ----------- | ------------------------ |
| `Binary::new` | all three operands compatible; `tdiv` additionally requires equal physical shapes and one dtype in {i16, i32, f16, f32} |
| `Unary::new`, `Scalar::new` | source and destination compatible |
| `Reduce::new` | destination keeps the row count and has one column; the source's valid region is non-empty on both axes; scratch is a tile, at least the source in every physical dimension; one element type across all three operands, and a `trowmin` source dtype in {i16, i32, f16, f32} |
| `Store::new` | the view is exactly the tile, or one extent is the tile's rounded up to a 16-block and the other equals it; element types must match, except an accumulator source, whose unscaled fix-pipe writeback allows the same dtype or f32 into f16/bf16 |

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

The scratch and dtype rules mirror `DeduceTileRowReductionType` in
`src/ir/op/tile_ops/reduction.cpp`, which is the source of truth: a row
reduction's scratch must be a same-dtype tile at least as large as the input,
and the result carries the input's element type.

## Converting a call site

Three steps, each of which was learned by getting it wrong:

1. **Render first, compare bytes.** Build the typed value beside the existing
   string emission and assert the two texts are equal. The renderer exists to
   make that comparison possible.
2. **Then delete the strings.** Not before — a conversion that changes the text
   and the structure at once cannot be bisected.
3. **Make the control semantic.** To prove a check is live, corrupt `v_col`,
   `rows` or `dtype` and watch construction fail. A check that no corruption can
   trip is inert, which is how a dtype comparison that returned `None` for every
   raw type went unnoticed.
