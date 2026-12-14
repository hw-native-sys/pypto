/*
 * Copyright (c) PyPTO Contributors.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * -----------------------------------------------------------------------------------------------------------
 */

/// Contract pins for `auto_name::ReserveUniqueName`, which has four callers:
/// `BuildRenameMapForDefs` (same header), `MaterializeDistTensorCtx`'s synthesized CommCtx
/// bindings, and orchestration codegen at `orchestration_codegen.cpp` and
/// `orchestration_stmt_codegen.cpp`. The codegen pair is the strongest reason these cases
/// exist: the reserved name is emitted verbatim into generated C++, so a change in the
/// sequence renames identifiers in shipped source, not just in IR.
///
/// The cursor overload exists only to keep a pass that reserves one name per IR node inside the
/// O(N log N) bound in `.claude/rules/pass-complexity.md`. It is a search hint, so the names it
/// produces must match the cursor-free sequence exactly; these cases are what stops an
/// optimisation there from silently renaming IR.

#include <cassert>
#include <set>
#include <string>

#include "pypto/ir/transforms/utils/auto_name_utils.h"

int main() {
  using pypto::ir::auto_name::NameSuffixCursors;
  using pypto::ir::auto_name::ReserveUniqueName;

  // Without a cursor: the bare base first, then `_1`, `_2`, ... Pre-existing callers rely on it.
  {
    std::set<std::string> used;
    assert(ReserveUniqueName("ctx", used) == "ctx");
    assert(ReserveUniqueName("ctx", used) == "ctx_1");
    assert(ReserveUniqueName("ctx", used) == "ctx_2");
  }

  // With a cursor: the same sequence, reached without rescanning the earlier reservations.
  {
    std::set<std::string> used;
    NameSuffixCursors cursors;
    assert(ReserveUniqueName("ctx", used, &cursors) == "ctx");
    assert(ReserveUniqueName("ctx", used, &cursors) == "ctx_1");
    assert(ReserveUniqueName("ctx", used, &cursors) == "ctx_2");
  }

  // Seeded names are skipped, and each base advances its own cursor independently.
  {
    std::set<std::string> used{"w_ctx", "w_ctx_1", "v_ctx"};
    NameSuffixCursors cursors;
    assert(ReserveUniqueName("w_ctx", used, &cursors) == "w_ctx_2");
    assert(ReserveUniqueName("v_ctx", used, &cursors) == "v_ctx_1");
    assert(ReserveUniqueName("w_ctx", used, &cursors) == "w_ctx_3");
  }

  // A cursor is a lower bound on the suffix to try, never a claim that the name is free: a name
  // added to `used_names` after the cursor passed it must still be skipped.
  {
    std::set<std::string> used;
    NameSuffixCursors cursors;
    assert(ReserveUniqueName("s", used, &cursors) == "s");
    used.insert("s_1");
    assert(ReserveUniqueName("s", used, &cursors) == "s_2");
  }

  // The pairing invariant, pinned as the failure it would cause rather than only documented:
  // a cursor carries how far ITS set was consumed, so reusing it against a fresh set skips
  // suffixes and renames a name that was free. Callers must discard both together.
  {
    std::set<std::string> first;
    NameSuffixCursors cursors;
    assert(ReserveUniqueName("ctx", first, &cursors) == "ctx");
    assert(ReserveUniqueName("ctx", first, &cursors) == "ctx_1");

    std::set<std::string> second;  // a new scope, but the cursor was not reset with it
    assert(ReserveUniqueName("ctx", second, &cursors) == "ctx_2");  // NOT "ctx" -- the bug
    NameSuffixCursors fresh;                                        // paired correctly
    std::set<std::string> third;
    assert(ReserveUniqueName("ctx", third, &fresh) == "ctx");
  }

  return 0;
}
