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

#include "pypto/backend/common/backend_registry.h"

#include <iterator>
#include <memory>
#include <string>
#include <utility>

#include "pypto/backend/common/backend.h"
#include "pypto/backend/common/backend_type.h"
#include "pypto/backend/common/soc.h"
#include "pypto/core/error.h"
#include "pypto/core/logging.h"

namespace pypto {
namespace backend {

BackendRegistry& BackendRegistry::Instance() {
  static BackendRegistry instance;
  return instance;
}

void BackendRegistry::Register(const std::string& type_name, CreateFunc func) {
  CHECK(!IsRegistered(type_name)) << "Backend type already registered: " << type_name;
  registry_[type_name] = std::move(func);
}

std::unique_ptr<Backend> BackendRegistry::Create(const std::string& type_name,
                                                 const std::shared_ptr<const SoC>& soc) {
  throw ValueError(
      "Cannot create backend instances via registry - backends are singletons. "
      "Use GetBackendInstance() instead.");
}

bool BackendRegistry::IsRegistered(const std::string& type_name) const {
  for (const auto& entry : singletons_) {
    if (entry.second.type_name == type_name) return true;
  }
  return registry_.find(type_name) != registry_.end();
}

std::unique_ptr<Backend> CreateBackendFromRegistry(const std::string& type_name,
                                                   const std::shared_ptr<const SoC>& soc) {
  throw ValueError(
      "Cannot create backend instances via registry - backends are singletons. "
      "Use GetBackendInstance() instead.");
}

void BackendRegistry::RegisterSingleton(BackendType type, const std::string& type_name,
                                        const std::string& enum_name, SingletonGetter getter) {
  CHECK(getter && !IsRegistered(type_name)) << "Invalid or duplicate backend singleton: " << type_name;
  CHECK(singletons_.find(type) == singletons_.end()) << "Backend type already registered: " << enum_name;
  const auto* instance = getter();
  CHECK(instance) << "Null backend singleton: " << enum_name;
  ordered_singletons_.reserve(singletons_.size() + 1);
  const auto entry = singletons_.emplace(type, Singleton{type_name, enum_name, instance}).first;
  ordered_singletons_.insert(ordered_singletons_.begin() + std::distance(singletons_.begin(), entry),
                             instance);
}

const Backend* BackendRegistry::GetSingleton(BackendType type) const {
  const auto it = singletons_.find(type);
  CHECK(it != singletons_.end())
      << "GetBackendInstance: unexpected BackendType (must be Ascend910 or Ascend950)";
  return it->second.instance;
}

std::string BackendRegistry::GetBackendTypeName(BackendType type) const {
  const auto it = singletons_.find(type);
  return it == singletons_.end() ? "Unknown" : it->second.enum_name;
}

}  // namespace backend
}  // namespace pypto
