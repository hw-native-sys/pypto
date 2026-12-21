# AnnotateGmOrigins Pass

`AnnotateGmOrigins` records which InCore tensor parameters come from provably
disjoint allocations in global memory (GM). PTOAS can use these groups when
checking whether two accesses through different arguments could overlap.

## Reading a kernel signature

Suppose orchestration allocates two tensors with `tensor.create` and passes
them to a kernel along with one of its own input tensors. When the arguments
have those origins at every call site, Tile and Buffer codegen both emit a
signature of this form:

```mlir
func.func @kernel(%arg0: !pto.ptr<f32> {pypto.gm_origin = 1 : i64},
                  %arg1: !pto.ptr<f32> {pypto.gm_origin = 2 : i64},
                  %arg2: !pto.ptr<f32> {pypto.gm_origin = 0 : i64})
```

Compare group numbers **within one function**. Distinct numbers prove disjoint
storage. Equal numbers permit overlap.

| Parameter origin | Emitted group |
| ---------------- | ------------- |
| External tensor, including an external output | `0`. The caller may supply the same tensor for several parameters. |
| Internal `tensor.create` | A positive number, allocated in parameter order. Views of one allocation share its number. |
| Conflicting call sites, unresolved lineage, or recursion | Omitted. The parameter may overlap any other parameter. |
| Tensor parameter of a standalone InCore entry with no call or submit sites | `0` for each tensor parameter. |

For example, if a second call supplies the first allocation for both
`arg0` and `arg1`, only `arg1` loses its annotation. It may alias `arg0`
on that call. Parameter direction carries no allocation information.

For an InCore leaf with one call site, a loop-carried tensor can have a
separate positive group even when its origin changes. Its initial value and
the previous iteration's yield must come from distinct local allocations,
both proven disjoint from every other tensor argument. The group applies
only to this signature. Neither allocation becomes the unique origin of the carry.

An orchestration helper can return a tensor parameter or a view of it. The
caller then uses the origin of the corresponding actual argument. If the
helper instead returns a tensor it allocated, two views of that result share
one group, while results from two separate call sites can have distinct
groups. If one branch returns the new allocation and another returns an input,
the returned tensor has unknown origin and its kernel parameter stays unmarked.

## Pipeline and scope

The default strategy runs this program pass after
[MaterializeValidShapeSymbols](57-materialize_valid_shape_symbols.md), when
device signatures and call arguments are final. All three memory planners
use the pass with Tile or Buffer IR. With software pipelining enabled,
the pipeline requires Tile IR and the PyPTO memory planner. Custom pipelines can call
`passes.annotate_gm_origins()` at the same point.

The analysis follows tensor origins through calls and submissions and stores
proven groups as integer function attributes `gm_origin.<parameter index>`.
Both [PTO emitters](../codegen/00-pto_codegen.md) use the original index
when ordering tensors before scalars in the native ABI. The annotation
covers declared GM tensor parameters of InCore, AIC, and AIV entries.
Runtime-injected pointers and SIMT/VF helper signatures carry no origin group.
