---
hide:
  - footer
---

# IR comparison

After a pass changes, the output reads `a + b` where it used to read `x + y`. Should a test fail on the new names? What if the output is `a + a`?

The first question depends on how variables correspond. The second example reuses one input twice. Try this experiment without compiling or running a kernel.

```python
from pypto import DataType, ir

span = ir.Span.unknown()
i64 = ir.ScalarType(DataType.INT64)
x, y, a, b = [ir.Var(name, i64, span) for name in ("x", "y", "a", "b")]
xy = ir.Add(x, y, DataType.INT64, span)
ab = ir.Add(a, b, DataType.INT64, span)
aa = ir.Add(a, a, DataType.INT64, span)

assert not ir.structural_equal(xy, ab)
assert ir.structural_equal(xy, ab, enable_auto_mapping=True)
assert not ir.structural_equal(xy, aa, enable_auto_mapping=True)
```

Here `x`, `y`, `a` and `b` have no enclosing function to establish a correspondence. They are free variables. The default comparison distinguishes their identities. With `enable_auto_mapping`, the comparison can pair `x` with `a` and `y` with `b`, but the mapping must remain one-to-one. For bound variables such as function parameters the comparison already uses the definitions to match them.

Use `ir.assert_structural_equal(expected, actual)` to locate a difference in a regression test. Compare IR at the same stage. Outlining can preserve the result while changing the structure. Conversely, equal structures alone cannot establish numerical correctness on the device. Use a [reference result](check.md#tracking-down-numerical-errors) for that. See the [comparison rules](../../dev/ir/03-structural_comparison.md).

## Serialization

A failure may first appear after a particular pass. To read the program later, use `program.as_python()`. To inspect nodes, parameters and types again in Python, serialize the IR to bytes and restore it.

```python
payload = ir.serialize(xy)
assert isinstance(payload, bytes)
restored = ir.deserialize(payload)
ir.assert_structural_equal(xy, restored, enable_auto_mapping=True)
```

This continues the example above. The restored expression has newly created free variables, so allow a mapping in the comparison. To save the [addition program](../entry-points.md#plprogram) to a file, run this in an empty example directory.

```python
from pypto import ir

ir.serialize_to_file(Add128, "add.msgpack")
copy = ir.deserialize_from_file("add.msgpack")
ir.assert_structural_equal(Add128, copy)
```

`add.msgpack` contains the program structure. It leaves out the values 2 and 3 in the input tensors and contains no executable kernel. Record inputs and compiler options separately to reproduce a numerical problem. To reuse compiled artifacts, see the [JIT cache](build.md#jit-cache). For more examples, read the [format description](../../dev/ir/04-serialization.md) and [round-trip tests](../../../../tests/ut/ir/transforms/test_serialization.py).

---

[Previous Types and semantics](ir-semantics.md) · [Architecture](../../index.md) · [Next Passes](passes.md)
