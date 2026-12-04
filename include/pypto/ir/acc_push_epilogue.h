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

#ifndef PYPTO_IR_ACC_PUSH_EPILOGUE_H_
#define PYPTO_IR_ACC_PUSH_EPILOGUE_H_

#include <map>
#include <string>

#include "pypto/core/dtype.h"

namespace pypto::ir {

/// Value-semantic pipe record with required layout, quant and relu fields.
using AccPushEpilogue = std::map<std::string, std::string>;

enum class AccPushControl { None, Scalar, Vector };

struct AccPushQuantMode {
  AccPushControl control;
  DataType source;
  DataType result;
  bool accepts_unsigned_byte = false;
};

// PTOAS requires explicit si8/ui8 for scalar byte payloads and si8 for vector byte payloads.
inline const std::map<std::string, AccPushQuantMode>& AccPushQuantModes() {
  using Control = AccPushControl;
  static const std::map<std::string, AccPushQuantMode> modes = {
      {"no_convert", {Control::None, DataType::FP32, DataType::FP32}},
      {"f32_f16", {Control::None, DataType::FP32, DataType::FP16}},
      {"f32_bf16", {Control::None, DataType::FP32, DataType::BF16}},
      {"req8_scalar", {Control::Scalar, DataType::INT32, DataType::INT8, true}},
      {"req8_vec", {Control::Vector, DataType::INT32, DataType::INT8}},
      {"deqf16_scalar", {Control::Scalar, DataType::INT32, DataType::FP16}},
      {"deqf16_vec", {Control::Vector, DataType::INT32, DataType::FP16}},
      {"qf322b8_pre_scalar", {Control::Scalar, DataType::FP32, DataType::INT8, true}},
      {"qf322b8_pre_vec", {Control::Vector, DataType::FP32, DataType::INT8}},
      {"qf322f16_pre_scalar", {Control::Scalar, DataType::FP32, DataType::FP16}},
      {"qf322bf16_pre_scalar", {Control::Scalar, DataType::FP32, DataType::BF16}},
      {"qs322bf16_pre_scalar", {Control::Scalar, DataType::INT32, DataType::BF16}},
      {"qs322bf16_pre_vec", {Control::Vector, DataType::INT32, DataType::BF16}},
      {"qf322hif8_pre_scalar", {Control::Scalar, DataType::FP32, DataType::HF8}},
      {"qf322fp8_pre_scalar", {Control::Scalar, DataType::FP32, DataType::FP8E4M3FN}},
  };
  return modes;
}

inline std::string ValidateAccPushEpilogue(const AccPushEpilogue& e) {
  if (e.size() != 3 || !e.count("layout") || !e.count("quant") || !e.count("relu")) {
    return "acc_push_epilogue requires exactly layout, quant and relu fields";
  }
  if (e.at("layout") != "nz2nd" && e.at("layout") != "nz2dn" && e.at("layout") != "nz2nz") {
    return "acc_push_epilogue.layout must be nz2nd, nz2dn or nz2nz";
  }
  if (!AccPushQuantModes().count(e.at("quant"))) {
    return "unsupported acc_push_epilogue.quant: " + e.at("quant");
  }
  if (e.at("relu") != "no_relu" && e.at("relu") != "normal_relu") {
    return "acc_push_epilogue.relu must be no_relu or normal_relu";
  }
  return "";
}

inline bool IsScalarAccPushQuant(const std::string& quant) {
  return AccPushQuantModes().at(quant).control == AccPushControl::Scalar;
}
inline bool IsVectorAccPushQuant(const std::string& quant) {
  return AccPushQuantModes().at(quant).control == AccPushControl::Vector;
}
inline DataType AccPushSourceDtype(const std::string& quant) { return AccPushQuantModes().at(quant).source; }
inline DataType AccPushResultDtype(const std::string& quant, DataType source) {
  return quant == "no_convert" ? source : AccPushQuantModes().at(quant).result;
}
inline bool AccPushAcceptsResult(const std::string& quant, DataType source, DataType result) {
  return result == AccPushResultDtype(quant, source) ||
         (result == DataType::UINT8 && AccPushQuantModes().at(quant).accepts_unsigned_byte);
}

}  // namespace pypto::ir
#endif  // PYPTO_IR_ACC_PUSH_EPILOGUE_H_
