---
hide:
  - footer
---

# 结构比较

假设你重写了一个 Pass。原来输出 `x + y`，现在打印成 `a + b`。换了变量名，测试应该失败吗？再把结果换成 `a + a` 呢？

第一种情况要看变量之间的对应关系。第二种把两个输入变成了重复使用同一个输入。用下面这段小实验就能看出区别，不需要编译或执行核函数。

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

`x`、`y`、`a`、`b` 在这里只是单独创建的变量，没有外层函数来说明谁和谁对应。这种变量叫自由变量。默认比较会区分它们的身份。开启 `enable_auto_mapping` 后，可以把 `x` 对应到 `a`，`y` 对应到 `b`，但仍要保持一一对应。对于函数参数这样已经有定义位置的变量，比较器本来就能根据定义对齐它们。

写回归测试时用 `ir.assert_structural_equal(expected, actual)`，失败时可以定位差异。先确认两份 IR 处在同一个阶段。拿提取核函数之前的程序去和提取之后的程序比较，计算结果可以完全相同，程序结构却已经变了。反过来，结构相同也不能证明设备上运行的数值正确。数值要用[参考结果](check.md#精度排查)验证。详见[结构比较规则](../../dev/ir/03-structural_comparison.md)。

## 序列化

遇到一个只在特定 Pass 后才出现的问题，想把当时的 IR 留给下一次调试。若只想读代码，用 `program.as_python()`。若还要在 Python 里继续访问节点、参数和类型，可把 IR 序列化为字节，再读回来。

```python
payload = ir.serialize(xy)
assert isinstance(payload, bytes)
restored = ir.deserialize(payload)
ir.assert_structural_equal(xy, restored, enable_auto_mapping=True)
```

这段接在上面的例子后面。恢复出来的表达式有新创建的自由变量，所以比较时要允许映射。若要把[加法程序](../entry-points.md#plprogram)保存到文件，可用下面的写法。请在空的示例目录里运行。

```python
from pypto import ir

ir.serialize_to_file(Add128, "add.msgpack")
copy = ir.deserialize_from_file("add.msgpack")
ir.assert_structural_equal(Add128, copy)
```

`add.msgpack` 里有程序结构，没有调用时张量里的 2 和 3，也没有能直接执行的核函数。复现数值问题还要记录输入和编译选项。想复用编译产物则去看 [JIT 缓存](build.md#jit-缓存)。序列化细节和更多测试见[格式说明](../../dev/ir/04-serialization.md)与[往返测试](../../../../tests/ut/ir/transforms/test_serialization.py)。

---

[上一页 类型与算子语义](ir-semantics.md) · [架构图](../../index.md) · [下一页 Pass 优化](passes.md)
