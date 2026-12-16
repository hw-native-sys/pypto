# Code Generation

After the passes, the IR for [`out[:] = pl.add(a, b)`](../../user/02-quickstart.md) contains a call and the kernel extracted from the `CORE_GROUP` block.
PyPTO turns the call into [C++ orchestration code](01-orchestration_codegen.md) that submits the addition task with `a`, `b` and `out`.
It emits [PTO code](00-pto_codegen.md) for the kernel that loads both tiles, adds them and writes the result to `out`.
For this example, PTOAS translates the kernel to C++ and PyPTO adds the entry point the [runtime](../../user/execution/01-run.md) calls.

| Page | What it covers |
| ---- | -------------- |
| [PTO Codegen](00-pto_codegen.md) | Generating PTO-ISA dialect MLIR from PyPTO IR |
| [Boxed Tile Extents](07-boxed-tile-extents.md) | Allocation grid checks and diagnostics for physical tile extents |
| [Orchestration Code Generation](01-orchestration_codegen.md) | Generating the host-side C++ that submits tasks to the runtime |
| [PTO Kernel Wrapper Generation](02-kernel_wrapper.md) | Connecting ptoas-generated kernels to runtime dispatch |
| [EmitC and VPTO VF Execution](03-vpto-vf-integration.md) | Separate VF helpers, synchronization contracts and persistent A5 execution |
| [Native SIMT Runtime Validation](04-simt-native-validation.md) | P0 GM-copy ABI, linked device image and persistent A5 acceptance |
| [SIMT Lowering and Execution](05-simt-lowering.md) | P3 explicit IR, GM/UB addressing, synchronization and A5 acceptance |

## See Also

- [Passes](../passes/index.md) — everything that must hold before codegen runs.
- [PTO ISA reference](../../reference/index.md) — the instruction semantics the generated code uses.
- [PTOAS Op Status Matrix](../ptoas-op-status.md) — which PTOAS ops are available to emit.

See [SIMT interface coverage](06-simt-interface-coverage.md) for task 11.7 additions and remaining limits.
