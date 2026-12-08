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

#ifndef SRC_IR_TRANSFORMS_EXPAND_MIXED_KERNEL_RESIDENT_MAT_H_
#define SRC_IR_TRANSFORMS_EXPAND_MIXED_KERNEL_RESIDENT_MAT_H_

#include "pypto/ir/function.h"

namespace pypto::backend {
struct AscendCrossCoreSpec;
}

namespace pypto::ir::resident_mat {

inline constexpr auto kReservation = "__resident_mat_reservation";
inline constexpr auto kVectorPeer = "__resident_mat_vector_peer";
inline constexpr auto kCubeOwner = "__resident_mat_cube_owner";

const backend::AscendCrossCoreSpec* GetPlacementSpec(const FunctionPtr& func);
// Place the input in Mat before L0 tiling sees its matmul. The split pass
// subsequently projects each marked update onto both members of the group.
FunctionPtr Place(const FunctionPtr& func);
FunctionPtr Lower(const FunctionPtr& func);

}  // namespace pypto::ir::resident_mat

#endif  // SRC_IR_TRANSFORMS_EXPAND_MIXED_KERNEL_RESIDENT_MAT_H_
