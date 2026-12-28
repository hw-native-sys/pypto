# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Conservative extern include scanning without invoking a compiler."""

import pytest
from pypto import runtime
from pypto.runtime import _artifact_sources, check_extern_cacheable
from pypto.runtime._extern_includes import UnsupportedArtifactInput, literal_includes


@pytest.mark.parametrize(
    "source, expected",
    [
        ('/*\n#include MACRO\n*/\n#include "real.h" // trailing comment', ["real.h"]),
        ('#if 0\n#if UNKNOWN\n#include BAD\n#endif\n#else\n#include "real.h"\n#endif', ["real.h"]),
        ('#if 1\n#include "real.h"\n#elif UNKNOWN\n#include BAD\n#else\n#include BAD\n#endif', ["real.h"]),
        ('#if UNKNOWN\n#include "a.h"\n#elif 1\n#include "b.h"\n#else\n#include BAD\n#endif', ["a.h", "b.h"]),
        ('#if (0)\n#include BAD\n#elif 0\n#include BAD\n#elif 1\n#include "real.h"\n#endif', ["real.h"]),
        ('const char* s = R"tag(\n#include MACRO\n)tag";\n#include "real.h"', ["real.h"]),
        ('// ignore \\\n#include MACRO\n#include "real.h"', ["real.h"]),
        ('#include \\\n"real.h"', ["real.h"]),
    ],
)
def test_only_possible_literal_includes_are_packaged(source, expected):
    assert list(literal_includes(source.encode())) == [('"', name) for name in expected]


@pytest.mark.parametrize("source", ["#include MACRO", "#if UNKNOWN\n#include MACRO\n#endif"])
def test_active_macro_include_has_specific_fallback_signal(source):
    with pytest.raises(UnsupportedArtifactInput, match="literal"):
        list(literal_includes(source.encode()))


@pytest.mark.parametrize("source", ["#endif", "#if 0", "#if 0\n#else\n#else\n#endif"])
def test_malformed_conditionals_are_not_classified_as_supported_fallback(source):
    with pytest.raises(ValueError) as exc:
        list(literal_includes(source.encode()))
    assert not isinstance(exc.value, UnsupportedArtifactInput)


def test_check_extern_cacheable_accepts_local_source_and_include_dir(tmp_path):
    assert "check_extern_cacheable" in runtime.__all__
    include_dir = tmp_path / "include"
    include_dir.mkdir()
    (include_dir / "helper.h").write_text("constexpr int K = 4;\n", encoding="utf-8")
    source = tmp_path / "kernel.cpp"
    source.write_text('#include "helper.h"\n', encoding="utf-8")

    assert check_extern_cacheable(source, [include_dir]) is None


def test_check_extern_cacheable_returns_reason_for_unsupported_input(tmp_path):
    target = tmp_path / "real.cpp"
    target.write_text("int f() { return 0; }\n", encoding="utf-8")
    link = tmp_path / "link.cpp"
    link.symlink_to(target)

    reason = check_extern_cacheable(link)
    assert isinstance(reason, str) and reason


def test_check_extern_cacheable_rejects_invalid_arguments(tmp_path):
    source = tmp_path / "kernel.cpp"
    source.write_text("int f() { return 0; }\n", encoding="utf-8")

    with pytest.raises(TypeError, match="extra_include_dirs"):
        check_extern_cacheable(source, str(tmp_path))

    with pytest.raises(TypeError, match="extra_include_dirs"):
        check_extern_cacheable(source, tmp_path)  # type: ignore[arg-type]

    with pytest.raises(TypeError, match="source"):
        check_extern_cacheable(123)  # type: ignore[arg-type]

    with pytest.raises(TypeError, match="entries"):
        check_extern_cacheable(source, [123])  # type: ignore[list-item]


def test_check_extern_cacheable_forwards_platform_runtime_and_binary_policy(tmp_path, monkeypatch):
    source = tmp_path / "kernel.cpp"
    source.write_text('#include "c_api/asc_simd.h"\n', encoding="utf-8")

    reason = check_extern_cacheable(source)
    assert isinstance(reason, str) and "c_api/asc_simd.h" in reason
    assert check_extern_cacheable(source, binary_policy="a5-text-only") is None

    captured: dict[str, object] = {}

    def spy_package(root, kernel, index, sdk_roots=None, *, platform=None, runtime_name=None):
        captured["kernel"] = dict(kernel)
        captured["index"] = index
        captured["platform"] = platform
        captured["runtime_name"] = runtime_name

    monkeypatch.setattr(_artifact_sources, "_package_external", spy_package)
    assert (
        check_extern_cacheable(
            source,
            [tmp_path],
            platform="a5",
            runtime_name="host_build_graph",
            binary_policy="a5-text-only",
        )
        is None
    )
    assert captured == {
        "kernel": {
            "source": str(source),
            "extra_include_dirs": [str(tmp_path)],
            "binary_policy": "a5-text-only",
        },
        "index": 0,
        "platform": "a5",
        "runtime_name": "host_build_graph",
    }


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
