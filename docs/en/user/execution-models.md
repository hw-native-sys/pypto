# Programming guide

## Orchestrator and InCore

Read the [vector addition](../../../examples/beginner/01_hello_world.py) from the caller inward. The Python caller allocates three tensors, compiles the entry and dispatches it. Inside the DSL, the chip-level Orchestrator describes which tasks consume and produce those tensors. The runtime orders tasks using dependencies. An InCore body describes what each task computes.

Use `with pl.at(level=pl.Level.CORE_GROUP):` for a compute region within the entry. To call the same compute body from multiple sites, define it with `@pl.jit.incore`. Mark output buffers with `pl.Out` and write through them. See [function boundaries](language/01-functions.md) and [task ordering](tasks/00-model.md).

## VF and SIMD

On Ascend 950, a vector function (VF) can express SIMD arithmetic on register lanes. In the [register example](../../../examples/advanced/05_register_add_mul.py), the InCore function first loads tiles into vector memory. Inside `pl.reg_scope()`, each iteration loads 64 FP32 lanes, computes `(x + y) * y` with two register operations, and stores through a lane mask. Sixteen iterations cover the 1024-element tile. The compiler outlines the region into a VF. Register values stay inside the region, and the caller consumes the written tile. See the [register operations and mask rules](../dev/language/06-register-operations.md).

## SPMD and MPMD

Use SPMD when each block runs the same computation on a different slice. In `for i in pl.spmd(n)`, use the block index to derive input and output offsets. Assign disjoint output regions to the blocks. The [scope guide](language/04-scopes.md) shows a complete launch and how to capture its task ID.

For MPMD, start with the distinct programs and the data each consumes. In the [mixed matrix multiplication example](../../../examples/advanced/03_mixed_kernel.py), the AIC computes a matrix product while AIV workers add bias to their own shards. The shard boundary determines which rows or columns each worker receives and where it writes. Follow the [mixed-kernel tutorial](tutorials/03-mixed-kernel.md) to compare staged and mixed implementations.
