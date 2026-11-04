# Collector control flow

The internal `pypto.language.tracing.collector` package instruments Python
functions and delivers events to a language-specific `Frame`. Its default
`NullFrame` executes host Python. This contract describes the collector; it does
not establish that a PTO adapter accepts every collector construct.

Preparation accepts indented function excerpts without removing whitespace
inside literals, including multiline strings, bytes, and f-strings. Source
events retain the original excerpt's columns and original file line numbers.

## Native lexical bindings

Comprehension assignment targets retain native local binders. Reads in attribute
and subscript targets use the current enclosing kernel bindings, including
rebound bases and indices, just like ordinary assignment targets.

Valueless local annotations leave names unbound. Attribute and subscript
annotations still evaluate their target base and indices in Python order,
including side effects and exceptions, without reading or writing the final
target. Function-local annotation expressions remain unevaluated.

Kernel locals live in the interpreter. Direct `locals()`, zero-argument `vars()`,
and zero-argument `dir()` calls in the kernel body are rejected during preparation
because Python's native local namespace does not contain those bindings.
`vars(obj)` and `dir(obj)` remain supported, as does native local reflection in
host-only nested helpers that do not capture kernel locals.

Nested helpers retain Python's lexical binding ownership. A `nonlocal` declaration
may update the nearest enclosing native function cell, including through other
helpers or class bodies. Class namespaces and names declared `global` do not
create function cells. A `nonlocal` targeting a kernel-owned instrumented local
remains unsupported and is rejected during preparation.

On Python 3.12+, generic function and class type parameters shadow kernel names
in their bodies, annotations, bounds, and class bases. Function defaults and
decorators retain their enclosing evaluation scope; future annotations retain
their original strings. Methods close over generic class type parameters while
skipping the class namespace, following native Python lookup.
