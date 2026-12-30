# Installation

Install PyPTO from source, verify the install, and find your way around the examples.

## Concept

PyPTO is a Python package with a compiled C++ core. Installing it builds that core, so
an install is a build: you need a C++17 toolchain and CMake in addition to Python.
[scikit-build-core](https://scikit-build-core.readthedocs.io/) drives CMake from `pip`,
so a plain `pip install` does the whole thing.

What you get from an install is the **compiler front end** — enough to write kernels and
inspect the IR they parse into. Two things are *not* installed by `pip` and are worth
knowing about before you follow a command that needs them:

| To do this | You also need |
| ---------- | ------------- |
| Write kernels, run the pass pipeline, read the IR | Nothing beyond the install |
| Compile a kernel to generated C++ | Nothing beyond the install. **ptoas** (distributed separately, versions pinned in `toolchain/versions.env`) adds the assembly step; `@pl.jit` detects whether it is present and skips that step when it is not |
| Run a compiled kernel | The runtime plus an NPU or a simulator platform |

### Optional AI agent skills

The [pypto-skills](https://github.com/hw-native-sys/pypto-skills) marketplace provides
plugins that teach supported AI coding agents the project's common workflows. These
plugins are installed into the agent, independently of the PyPTO Python package:

| Plugin | Intended for | Included workflows |
| ------ | ------------ | ------------------ |
| `pypto-user` | PyPTO users | Generate IR traces and profile in-core kernels |
| `pypto-developer` | PyPTO contributors | Git, pull request, issue, and branch workflows |

For Codex:

```bash
codex plugin marketplace add hw-native-sys/pypto-skills
codex plugin add pypto-user@pypto-skills

# Optional: add contributor workflows too
codex plugin add pypto-developer@pypto-skills
```

For Claude Code:

```bash
claude plugin marketplace add hw-native-sys/pypto-skills
claude plugin install pypto-user@pypto-skills

# Optional: add contributor workflows too
claude plugin install pypto-developer@pypto-skills
```

The verification below deliberately stays in the first row.

## Quickstart

### uv installation

With uv installed, run from the repository root:

```bash
git submodule update --init --recursive
uv sync
uv run python examples/intermediate/05_assemble.py
```

uv uses any compatible Python 3.10+ interpreter to create `.venv` and installs
the dependencies in `pyproject.toml`. The default `dev` group includes the
development dependencies and the tools needed to build PyPTO and the runtime
without build isolation.

PyTorch (`torch>=2.0.0`) comes from the official CPU wheel index. Other packages
use your default index, set through your user-level uv configuration,
`UV_DEFAULT_INDEX`, or `uv sync --default-index <index-url>`.

`uv sync` updates the environment and writes a local `uv.lock`, which Git
ignores. New checkouts resolve dependencies within their declared version
ranges, so versions may differ between environments. `--locked` requires an
existing lockfile that matches the project.

Install ptoas separately with `uv tool install <wheel>`. The release is pinned
in `toolchain/versions.env`; choose a wheel that matches the tool's Python
interpreter and platform.

For runtime installation and platform requirements, see the
[runtime documentation](https://hw-native-sys.github.io/simpler/).

### pip installation

```bash
git clone https://github.com/hw-native-sys/pypto.git
cd pypto

# CPU-only torch first — the default wheel pulls ~2 GB of CUDA dependencies
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e .
```

Verify:

```bash
python -c "import pypto.language as pl; from pypto import ir; print(len(pl.__all__), 'exports')"
```

Expected output — the count moves as operators are added, so treat a different number as
fine and a traceback as the real signal:

```text
226 exports
```

Then check that a real kernel makes it through the pass pipeline. `lower()` specializes
the JIT function, runs the configured pass pipeline, and returns the post-pass
`ir.Program`. It performs no code generation and does not populate the compiled-program
cache, so this needs neither ptoas nor a device. Use `compile()` to verify code generation.
Run the checked-in lowering example rather than piping a function to `python -`:
`@pl.jit` reads the decorated function's source, which is unavailable on stdin.

```bash
python examples/kernels/05_assemble.py
```

The final line is:

```text
OK
```

If that prints, the C++ core imported, the parser built IR, and the whole pass pipeline
ran. A traceback here is the real signal — the exact wording of the line is not.

## Mechanics

### Prerequisites

| Requirement | Version | Notes |
| ----------- | ------- | ----- |
| Python | ≥ 3.10 | `requires-python` in `pyproject.toml`; the DSL uses 3.10+ syntax |
| CMake | ≥ 3.15 | Invoked by scikit-build-core, not by you |
| C++ compiler | C++17 | GCC or Clang. `CMAKE_CXX_STANDARD 17` is required, not merely preferred |
| numpy | ≥ 2.0 | Installed automatically |
| torch | ≥ 2.0 | Installed automatically, but install the CPU wheel first (see below) |
| nanobind | ≥ 2.0, < 3 | Build-time only; fetched automatically |
| scikit-build-core | ≥ 0.10 | Build backend; fetched automatically |

The ranges above are what pypto is compatible with. The exact versions CI
builds against are pinned in `build-constraints.txt` at the repository root. To
reproduce a CI build locally, point pip at it:

```bash
PIP_BUILD_CONSTRAINT=$PWD/build-constraints.txt \
PIP_CONSTRAINT=$PWD/build-constraints.txt \
    pip install -e .
```

Both variables, because they cover different pip versions:
`PIP_BUILD_CONSTRAINT` is the one pip applies to build dependencies from 26.2
on, and `PIP_CONSTRAINT` is what earlier pip honours there. With only the
latter, a recent pip resolves `[build-system] requires` freely again and the
build is no longer the one CI validated.

**Install the CPU torch wheel before PyPTO.** `pip install -e .` resolves `torch>=2.0.0`
to the default wheel, which carries the full CUDA stack — around 2 GB that a PyPTO
workflow never uses. Installing `torch` from the CPU index first makes the later resolve
a no-op.

### Install modes

```bash
pip install -e .            # editable — Python edits take effect without reinstalling
pip install .               # regular install
pip install -e ".[dev]"     # editable + pytest, ruff, pyright, clang-tidy
```

Editable mode is the right default while working on PyPTO itself. Note that it is
editable for *Python* only: changing C++ under `src/` or `include/` still requires a
rebuild.

### Build options

The default build type is `RelWithDebInfo` — optimized, with debug symbols. Override it
through the environment:

```bash
CMAKE_BUILD_TYPE=Release pip install .
```

`RelWithDebInfo` carries full debug info, which is what a debugger needs — and also most
of the artifact: the extension is 304 MiB, of which 292 MiB is DWARF. Set
`PYPTO_DEBUG_INFO_LEVEL=1` to keep only what backtraces read, the function descriptions
and line-number tables. The extension drops to 62 MiB and its wheel to 18 MiB, the
compile is about a third faster, and the `C++ Traceback` in an error message is
unchanged. What goes is local variables and types, so keep the default whenever you
plan to attach a debugger:

```bash
SKBUILD_CMAKE_DEFINE=PYPTO_DEBUG_INFO_LEVEL=1 pip install .
```

The `libbacktrace` dependency uses different parallelism policies for the two build
generators. With Unix Makefiles, its build and install steps share the outer GNU
Make jobserver, so `cmake --build build --parallel N` controls their shared budget.
With Ninja, both steps use a finite local budget, selected at CMake configuration
time in this order:

1. The explicit CMake option `-DPYPTO_EXTERNAL_BUILD_JOBS=N`.
2. The nonempty `CMAKE_BUILD_PARALLEL_LEVEL` environment variable.
3. One job when neither is supplied.

For a Ninja-based pip build, an explicit dependency budget can be passed as:

```bash
SKBUILD_CMAKE_DEFINE=PYPTO_EXTERNAL_BUILD_JOBS=2 pip install .
```

The selected value must be a positive decimal integer; an explicitly empty CMake
option is an error, while an empty environment variable uses the default. The
option applies only to non-Makefile generators. Ninja's outer tasks and the
dependency do not share a global budget. Changing only the later build command's
`--parallel` value does not update the dependency budget; reconfigure to change it.

`ccache` is detected and used automatically when present, which makes repeated builds
substantially cheaper:

```bash
sudo apt-get install ccache   # Debian / Ubuntu
brew install ccache           # macOS
```

### Where compile output goes

Compiling a program writes generated code, reports, and pass dumps to a timestamped
directory under `build_output/` in the current working directory. `PYPTO_PROG_BUILD_DIR`
relocates that base — it is a **runtime environment variable**, read per process:

```bash
PYPTO_PROG_BUILD_DIR=/scratch/pypto-out python my_kernel.py
```

### A tour of the examples

The seven topics below give the recommended reading order. Numbered files show
the order within each topic.

**`examples/basics/`** — one language concept per example.

| File | Shows |
| ---- | ----- |
| `01_hello_world.py` | The smallest complete program |
| `02_elementwise.py` | Tile add and multiply, and a loop over chunks |
| `03_scalar_ops.py` | A scalar operand |
| `04_activation.py` | ReLU, SiLU, GELU, SwiGLU, and GeGLU |
| `05_matmul.py` | One 64x64 matmul on the cube |
| `06_concat.py` | Two tiles written into disjoint column ranges |
| `07_cross_function_calls.py` | `@pl.jit.inline` helpers expanded at the call site |

**`examples/kernels/`** — fusion, tiling, and reductions.

| File | Shows |
| ---- | ----- |
| `01_fused_linear.py` | Cube matmul with vector bias-add and ReLU |
| `02_softmax.py` | Row-wise softmax |
| `03_normalization.py` | RMSNorm and LayerNorm |
| `04_matmul_acc.py` | K-dimension tiling with an accumulator |
| `05_assemble.py` | Writing a tile into a target at an offset |
| `06_dyn_valid_shape.py` | A runtime-narrowed valid extent |
| `07_split_k.py` | Splitting the reduction dimension |
| `08_auto_tile_matmul.py` | Compiler-driven L0 tiling |
| `09_mixed_kernel.py` | Cube and vector in one scope, with three split modes |

**`examples/orchestration/`** — dependencies and graph execution.

| File | Shows |
| ---- | ----- |
| `01_task_graph.py` | An inferred edge and a declared edge |
| `02_vector_dag.py` | Three InCore kernels wired into a DAG |
| `03_moe_graph_predicate.py` | MoE routing with dispatch predicates in a recorded graph |
| `04_phase_fence_dep_compression.py` | Whole-array TaskId fences between fan-out stages |

**`examples/runtime/`** — host-side dispatch and worker management.

| File | Shows |
| ---- | ----- |
| `explicit_dispatch.py` | Registering once and dispatching many times |
| `multi_program_kv_cache.py` | A resident buffer shared across programs |
| `distributed_callback.py` | A Python callback as a HOST `SubWorker` |

**`examples/distributed/`** — 16 simulator tutorials from `01_hello_rank.py`
through `16_putting_it_together.py`, covered in the [distributed walkthroughs](distributed/05-tutorials.md).
The hardware example `gloo_shmem_collectives.py` uses Gloo and TorchNPU SHMEM
windows, and `gloo_shmem_utils.py` provides shared helpers.

**`examples/a5/`** — register, SIMT, and VF examples for Ascend A5.

| File | Shows |
| ---- | ----- |
| `01_register_add_mul.py` | Register-scope addition and multiplication |
| `02_simt_compaction.py` | Warp compaction with ballot or shuffle scan |
| `03_simt_row_update.py` | SIMT row updates in a mixed Tile/SIMT kernel |
| `04_simt_strided_copy.py` | Strided copies between GM views |
| `05_simt_atomic_histogram.py` | Histogram counts and membership masks |
| `06_simt_scalar_conversion.py` | Scalar conversions, rounding, and bitcasts |
| `07_vf_emitc_vpto.py` | A persistent Tile/VF adapter using EmitC/VPTO |
| `08_vf_adapter_ub_overlap.py` | Overlapping UB views in a Tile/VF adapter |
| `cannbotdsl/` | PV context and QK scores with the optional CANNBoTDSL |

The first six A5 scripts compile on the CPU when invoked without a device argument.

**`examples/models/`** — multi-kernel models and vLLM Ascend integrations.

| File | Shows |
| ---- | ----- |
| `01_ffn.py` | An FFN module |
| `02_flash_attention.py` | Loop-carried state and nested `if` / `pl.yield_` |
| `03_llama_mini.py` | A complete small LLaMA-style model |
| `paged_attention/01_basic.py` | Online softmax in a four-kernel pipeline |
| `paged_attention/02_batch.py` | Batch loops inside the kernels |
| `paged_attention/03_dynamic.py` | Dynamic shapes with `pl.dynamic()` |
| `paged_attention/04_multi_config.py` | Unroll grouping and shapes from `pl.tensor.dim()` |
| `paged_attention/05_spmd.py` | Batch parallelism across SPMD blocks |
| `deepseek_v4_flash/` | DeepSeek V4 Flash on vLLM Ascend |
| `qwen3_tp/` | Tensor-parallel Qwen3 on vLLM Ascend |
| `vllm_ascend_utils.py` | Shared utilities for the vLLM Ascend workers |

These starter commands compile with PTOAS and then dispatch with `RunConfig()`.
They require the runtime and a device or simulator.

```bash
python examples/basics/01_hello_world.py    # needs runtime + device/simulator
python examples/kernels/02_softmax.py       # needs runtime + device/simulator
python examples/models/01_ffn.py            # needs runtime + device/simulator
```

### Running the test suite

```bash
pip install -e ".[dev]"

python -m pytest tests/ut -n auto --maxprocesses 8 -v      # unit tests
python -m pytest tests/ut/core/test_error.py -v            # one file
```

System tests live under `tests/st/` and need a device or simulator; see
`tests/st/README.md`.

## Edge Cases

> **Fatal pitfall:** installing PyPTO before the CPU torch wheel silently pulls the full
> CUDA torch distribution — roughly 2 GB of packages that nothing in a PyPTO workflow
> loads. There is no error and no warning; the only symptom is a very long install and a
> very large environment. Install `torch` from the CPU index *first*.

| Symptom | Likely cause | Fix |
| ------- | ------------ | --- |
| **C++ compile errors during `pip install`** | Toolchain older than the C++17 features the sources use | Point CMake at a newer compiler: `CMAKE_CXX_COMPILER=/path/to/g++ pip install -e .` |
| **`ImportError` on `pypto_core` after editing C++** | Editable installs track Python only | Rebuild: `pip install -e . --no-build-isolation` |
| **Import succeeds but a new binding is missing** | Stale `.so` copied next to the Python sources | Rebuild, and confirm the `.so` under `python/pypto/` is newer than your C++ edit |
| **Install pulls gigabytes of nvidia packages** | torch resolved from the default index | `pip install torch --index-url https://download.pytorch.org/whl/cpu` first |
| **Compile output appears in an unexpected directory** | `PYPTO_PROG_BUILD_DIR` set in the environment | Unset it, or pass `output_dir=` to `ir.compile` |

**Environment variables vs. compile-time macros.** `PYPTO_PROG_BUILD_DIR` and
`PYPTO_VERIFY_LEVEL` are read from the process environment at runtime, so
`VAR=value python kernel.py` works. `SIMPLER_HOST_STRACE` and `SIMPLER_DFX` are
**compile-time macros of the runtime**, set with `-DXXX=1` when the runtime is built —
exporting them in a shell does nothing.

## See Also

- [Quickstart](02-quickstart.md) — your first kernels, once the import works.
- [Programming Model](03-programming-model.md) — the abstractions those kernels are built from.
- [PTO Project Ecosystem](../dev/00-ecosystem.md) — how PyPTO, PTOAS, pto-isa, and the runtime relate.
- [Runtime documentation](https://hw-native-sys.github.io/simpler/) — installing and operating the runtime that executes compiled programs.
