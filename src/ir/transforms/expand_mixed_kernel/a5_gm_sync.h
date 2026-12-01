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

#ifndef SRC_IR_TRANSFORMS_EXPAND_MIXED_KERNEL_A5_GM_SYNC_H_
#define SRC_IR_TRANSFORMS_EXPAND_MIXED_KERNEL_A5_GM_SYNC_H_

#include <cstddef>
#include <optional>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "pypto/ir/core_affinity_kind.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/stmt.h"

namespace pypto::ir::expand_mixed_kernel {

struct GmAccess {
  StmtPtr stmt;
  CallPtr call;
  core_affinity::CoreAffinity affinity;
  size_t order;
  const Stmt* outer;  // Top-level statement containing this access.
  bool uniform_control;
  bool in_loop;
};

struct GmAccessPhase {
  std::vector<GmAccess> stores;
  std::vector<GmAccess> loads;
};

// A constant separating axis suffices even when the other offset is dynamic.
bool HasDisjointOutputStores(const GmAccessPhase& phase, const Var* origin);
bool IsUniformScalar(const ExprPtr& expr, const std::unordered_set<const Var*>& uniform);

// Tuple projections and control-flow joins can refer to several allocations.
// Follow their candidate sources when a GM access or an opaque use occurs.
class AmbiguousGmAliases {
 public:
  void Connect(const Var* result, const Var* source);
  void PropagateEscapes(std::unordered_set<const Var*>& escaped) const;
  void Check(const std::unordered_map<const Var*, GmAccessPhase>& phases,
             const std::vector<const Var*>& origin_order) const;

 private:
  std::unordered_map<const Var*, std::vector<const Var*>> possible_sources_;
};

class A5GmSyncPlan {
 public:
  void Add(const GmAccessPhase& phase, const Var* origin);
  void Emit(int aiv_lanes, std::optional<size_t> first_fifo, bool unknown_protocol,
            std::unordered_map<const Stmt*, StmtPtr>& replacements,
            std::unordered_map<const Stmt*, std::vector<StmtPtr>>& after_outer) const;

 private:
  struct Fence {
    GmAccess producer;
    bool publish_after_outer;
    bool vector_reads;
    bool vector_writes;
    bool prior_read;
    bool prior_write;
  };
  std::vector<Fence> fences_;
};

}  // namespace pypto::ir::expand_mixed_kernel

#endif  // SRC_IR_TRANSFORMS_EXPAND_MIXED_KERNEL_A5_GM_SYNC_H_
