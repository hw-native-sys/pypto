# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Regression tests for the docs symbol-coverage gate."""

from pathlib import Path

import check_docs_symbol_coverage as coverage
import pytest


def test_catalog_rows_parse_api_links(tmp_path: Path) -> None:
    """The catalog's reference-link API cell contributes its pld.tensor name."""
    catalog = tmp_path / "catalog.md"
    catalog.write_text(
        "\n## Distributed\n\n"
        "| Operation | API |\n"
        "| --- | --- |\n"
        "| AllReduce | [`pld.tensor.allreduce`][pypto.language.distributed.op.tensor_ops.allreduce] |\n"
        "\n## Next\n",
        encoding="utf-8",
    )
    assert coverage.catalog_distributed_names(catalog) == {"allreduce"}


def test_catalog_rows_reject_multiple_tensor_apis(tmp_path: Path) -> None:
    """One catalog row must not stand in for two tensor operators."""
    catalog = tmp_path / "catalog.md"
    catalog.write_text(
        "\n## Distributed\n\n"
        "| Operation | API |\n"
        "| --- | --- |\n"
        "| Combined | `pld.tensor.allreduce`, `pld.tensor.allgather` |\n"
        "\n## Next\n",
        encoding="utf-8",
    )
    with pytest.raises(coverage.CatalogError):
        coverage.catalog_distributed_names(catalog)


def test_catalog_ignores_fenced_example(tmp_path: Path) -> None:
    """A fenced table example is not a catalog row."""
    catalog = tmp_path / "catalog.md"
    catalog.write_text(
        "\n## Distributed\n\n"
        "```text\n"
        "| Operation | API |\n"
        "| --- | --- |\n"
        "| AllReduce | [`pld.tensor.allreduce`][ref] |\n"
        "```\n"
        "\n## Next\n",
        encoding="utf-8",
    )
    assert coverage.catalog_distributed_names(catalog) == set()


def test_fenced_heading_does_not_end_distributed_section(tmp_path: Path) -> None:
    catalog = tmp_path / "catalog.md"
    catalog.write_text(
        "# Catalog\n\n## Distributed\n\n"
        "```text\n## Example\n```\n\n"
        "| Operation | API |\n"
        "| --- | --- |\n"
        "| Put | `pld.tensor.put` |\n",
        encoding="utf-8",
    )
    assert coverage.catalog_distributed_names(catalog) == {"put"}


def test_fenced_distributed_section_does_not_count(tmp_path: Path) -> None:
    catalog = tmp_path / "catalog.md"
    catalog.write_text(
        "# Catalog\n\n```markdown\n## Distributed\n\n"
        "| Operation | API |\n"
        "| --- | --- |\n"
        "| Put | `pld.tensor.put` |\n"
        "```\n",
        encoding="utf-8",
    )
    with pytest.raises(coverage.CatalogError, match="no '## Distributed' section"):
        coverage.catalog_distributed_names(catalog)


def test_catalog_requires_table_header_and_separator(tmp_path: Path) -> None:
    """Pipe-prefixed data lines are not a catalog table without the standard header."""
    catalog = tmp_path / "catalog.md"
    catalog.write_text(
        "\n## Distributed\n\n| AllReduce | [`pld.tensor.allreduce`][ref] |\n\n## Next\n",
        encoding="utf-8",
    )
    assert coverage.catalog_distributed_names(catalog) == set()


def test_catalog_missing_section_is_reportable(tmp_path: Path) -> None:
    """A missing Distributed section is a CatalogError, not an unconditional exit."""
    catalog = tmp_path / "catalog.md"
    catalog.write_text("\n## Other\n", encoding="utf-8")
    with pytest.raises(coverage.CatalogError):
        coverage.catalog_distributed_names(catalog)


def test_catalog_missing_file_is_reportable(tmp_path: Path) -> None:
    """An unreadable catalog is a CatalogError so --report can still return 0."""
    with pytest.raises(coverage.CatalogError):
        coverage.catalog_distributed_names(tmp_path / "missing.md")


def test_qualified_pld_does_not_collapse_categories(tmp_path: Path) -> None:
    """`pld.tensor.get` must not satisfy the qualified check for `pld.tile.get`."""
    (tmp_path / "page.md").write_text("Use `pld.tensor.get`.\n", encoding="utf-8")
    assert coverage.documented_qualified_pld(tmp_path) == {"pld.tensor.get"}


def test_qualified_pld_includes_short_form_aliases(tmp_path: Path) -> None:
    """Qualified short-form aliases count without collapsing category paths."""
    (tmp_path / "page.md").write_text("Use `pld.put_async` and `pld.tensor.put_async`.\n", encoding="utf-8")
    assert coverage.documented_qualified_pld(tmp_path) == {
        "pld.put_async",
        "pld.tensor.put_async",
    }


def test_deferred_symbols_are_namespace_qualified(monkeypatch: pytest.MonkeyPatch) -> None:
    """A deferred pld symbol must not exempt a same-named API in another namespace.

    ``is_deferred`` matches the fully qualified name only, so an entry never
    exempts the same bare name elsewhere. ``pld.tile.put_async`` was the original
    negative case; it is now deferred in its own right, so the check uses
    ``pld.tensor.put``, which shares a prefix with a deferred entry but is a
    different, documented operator.

    ``pld.put_async`` is deliberately *not* deferred: ``distributed.__all__``
    exports no such short alias, and a deferral for a name nothing exports would
    sit ready to suppress a real gap if the alias were added later.
    """
    # Use a synthetic entry rather than a live one: every real deferral is
    # meant to be retired, so pinning the positive case to one makes this
    # test fail on the success condition -- someone finishing the docs.
    monkeypatch.setitem(coverage.DEFERRED, "pld.tensor.put_async", "synthetic")
    assert coverage.is_deferred("pld.tensor.put_async")
    assert not coverage.is_deferred("pld.tile.get_async")
    assert not coverage.is_deferred("pld.put_async")
    assert not coverage.is_deferred("pl.put_async")
    assert not coverage.is_deferred("pld.tensor.put")
    assert not coverage.is_deferred("put_async")


def test_deferred_entries_name_real_exports() -> None:
    """Every ``DEFERRED`` key must be exported by the namespace its prefix names.

    This is the invariant the gate enforces at runtime. Asserting it here as well
    means a phantom entry fails the unit suite immediately, rather than only when
    someone reads the gate's output.
    """
    exported = {
        f"{prefix}.{name}"
        for prefix, module in coverage.QUALIFIED_NAMESPACES
        for name in coverage.namespace_exports(prefix, coverage.read_all_names(module))
    }
    exported.update(
        f"{label}.{name}"
        for label, paths in coverage.NAMESPACES
        for name in coverage.namespace_exports(label, coverage.collect_all_names(paths))
    )
    _, phantom = coverage.deferred_rot(coverage.DEFERRED, set(), exported)
    assert not phantom, f"DEFERRED entries naming no export: {phantom}"


def test_deferred_rot_checks_pl_entries_too() -> None:
    """A ``pl.*`` deferral must be stale- and phantom-checked like a ``pld.*`` one.

    The stale check used to compare against the pld-qualified extractor alone,
    which can never yield ``pl.<name>``, and the phantom check skipped every key
    not starting with ``pld.``. A ``pl`` entry could therefore stay after its
    symbol was documented, or name a symbol nothing exports, while the gate
    still exited 0.
    """
    deferred = {
        "pl.documented_somewhere": "batch X",
        "pl.never_exported": "batch X",
        "pld.tensor.put_async": "batch Y",
    }
    stale, phantom = coverage.deferred_rot(
        deferred,
        documented_qualified={"pl.documented_somewhere", "pld.tensor.put_async"},
        exported_qualified={"pl.documented_somewhere", "pld.tensor.put_async"},
    )
    assert stale == ["pl.documented_somewhere", "pld.tensor.put_async"]
    assert phantom == ["pl.never_exported"]


def test_exclusions_are_scoped_to_their_namespace() -> None:
    """A ``pl`` plumbing name must not exempt a same-named ``pld`` category operator.

    ``prefetch`` is a ``pl`` namespace entry, but would be a real operator if a
    ``pld.tensor`` category exported it; ``tensor`` is a namespace in ``pl`` and
    in the ``pld`` package, yet nothing inside ``pld.tensor`` is a namespace. A
    global bare-name filter would drop both from qualified coverage and from the
    catalog requirement, silently exempting them.
    """
    names = ["prefetch", "tensor", "put"]
    assert coverage.namespace_exports("pl", names) == ["put"]
    assert coverage.namespace_exports("pld", names) == ["prefetch", "put"]
    assert coverage.namespace_exports("pld.tensor", names) == names


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
