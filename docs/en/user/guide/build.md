---
hide:
  - footer
---

# Compilation

The first addition took seconds. The second was fast. Did the computation get faster or did you skip compilation? Separate program generation from execution, then check which results were reused.

## Entry points

Start with the [entry examples](../entry-points.md). Pick the operation that returns what you need.

| Goal | Call | Result |
| ---- | ---- | ------ |
| Inspect input shapes and scopes | `add.specialize(a, b, out)` | Pre-pass IR |
| Inspect transformations | `add.lower(a, b, out)` | Post-pass IR |
| Generate a program to call later | `compiled = add.compile(a, b, out)` | `CompiledProgram` |
| Compile a handwritten `@pl.program` | `compiled = ir.compile(Add128)` | Also a `CompiledProgram` |

The first two calls generate no kernel files. After either compilation call, run `compiled(a, b, out)` to write the result. To prepare the binaries in advance, use `add.warmup(a, b, out)` on the JIT entry. Warmup requires the target toolchain and leaves the addition unexecuted. See the [compiler options](../execution/00-compile.md) and [entry implementation](../../../../python/pypto/jit/decorator.py).

## JIT cache

Within a process, JIT functions can reuse compiled objects. To reuse files in another process, opt into persistent caching. Replace compilation and execution in the example with this code. Use a trusted directory because the cache stores executable code.

```python
from pathlib import Path

import pypto

pypto.configure_cache(pypto.CacheConfig(enabled=True, root=Path("kernel-cache")))
for value in (2.0, 7.0):
    a.fill_(value)
    compiled = add.compile(a, b, out)
    compiled(a, b, out)
    torch.testing.assert_close(out, a + b)
    print(pypto.cache_stats())
```

Compare the two sets of counters. Start with an empty directory, then change only the values in `a`. A hit on a live object increments `object_hits`. Run the same file in a new process and inspect `generated_hits` or `ready_hits`. The counters accumulate within a process and restart in the next one.

Shapes, data types, source, compiler options and toolchain identity can affect reuse. For repeated misses, inspect `last_bypass_reason`. A pass dump, compilation profiling or an explicit output directory forces fresh compilation to produce the requested files. See the [cache rules](../../dev/10-jit-cache.md) and [bypass conditions](../../../../python/pypto/runtime/jit_cache.py).

## Artifacts

Why can the first execution take time when generated files already exist? Inspect `print(compiled.output_dir)` and distinguish two cache stages.

- `GENERATED` stores generated code and configuration. You can reuse these files and still need a binary build at first execution.
- `BINARY_READY` means the binaries and loader information required by the specification are ready. Execution or warmup can complete this step.

The store validates manifests and files. A single copied kernel lacks the matching orchestration code and metadata required to restore a program. To reuse an existing output directory, follow [`CompiledProgram.from_dir`](cg-artifacts.md#compiledprogram). See the [artifact store](../../dev/09-artifact-store.md) for internals.

## IR verifier

After changing a pass, check whether its result still meets the requirements for that stage. Try the default rules on the [handwritten addition](../entry-points.md#plprogram) without executing a kernel.

```python
from pypto.pypto_core import passes

props = passes.get_default_verify_properties()
diagnostics = passes.PropertyVerifierRegistry.verify(props, Add128)
if diagnostics:
    print(passes.PropertyVerifierRegistry.generate_report(diagnostics))
else:
    print("OK")
```

An empty list means the selected checks reported no issues. Variables must be defined before use, while SSA form only becomes a requirement after its conversion pass. On failure, save [IR snapshots](debug.md#pass-dump) on both sides of the transformation that first broke the rule. Valid IR can still compute `a + a` when you intended `a + b`, so test [numerical accuracy](check.md#tracking-down-numerical-errors) separately. See the [verification rules](../../dev/passes/99-verifier.md).

---

[Previous Extensions and calling conventions](cg-extensions.md) · [Architecture](../../index.md) · [Next Ascend backend](ascend.md)
