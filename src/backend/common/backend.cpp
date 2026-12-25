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

#include "pypto/backend/common/backend.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <fstream>
#include <ios>
#include <iterator>
#include <map>
#include <memory>
#include <optional>
#include <queue>
#include <set>
#include <string>
#include <string_view>
#include <typeindex>
#include <unordered_map>
#include <utility>
#include <variant>
#include <vector>

#include "pypto/backend/common/backend_registry.h"
#include "pypto/backend/common/backend_type.h"
#include "pypto/backend/common/layout_contract.h"
#include "pypto/backend/common/op_rules.h"
#include "pypto/ir/memory_allocator_policy.h"
#include "pypto/sync/isa_macro_resources.h"

// clang-format off
#include <msgpack.hpp>
// clang-format on

#include "pypto/backend/common/soc.h"
#include "pypto/core/any_cast.h"
#include "pypto/core/logging.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/pipe.h"
#include "pypto/ir/type.h"
#include "pypto/ir/type_inference.h"
#include "pypto/sync/resource_catalog.h"

namespace pypto {
namespace backend {

const std::vector<const Backend*>& GetBuiltInBackends() {
  return BackendRegistry::Instance().GetAllSingletons();
}

const Backend* GetBackendInstance(BackendType type) { return BackendRegistry::Instance().GetSingleton(type); }

std::string BackendTypeToString(BackendType type) {
  return BackendRegistry::Instance().GetBackendTypeName(type);
}

const sync::ResourceCatalog* Backend::GetSyncResourceCatalog() const {
  return GetExtension<sync::ResourceCatalog>();
}

void Backend::PopulateLoweringPasses(ir::PassPipeline&, const BackendLoweringOptions&) const {}

std::optional<sync::IsaMacroResources> Backend::FindIsaMacroResources(const std::string&) const {
  return std::nullopt;
}

std::vector<std::string> Backend::GetIsaMacroNames() const { return {}; }

void Backend::RegisterExtensionRaw(std::type_index key, const void* ext, const char* type_name) {
  CHECK(ext != nullptr) << "Cannot register a null backend extension: " << DemangleTypeName(type_name);
  const bool inserted = extensions_.emplace(key, ext).second;
  CHECK(inserted) << "Backend extension already registered: " << DemangleTypeName(type_name);
}

const void* Backend::GetExtensionRaw(std::type_index key) const {
  const auto it = extensions_.find(key);
  return it == extensions_.end() ? nullptr : it->second;
}

const void* Backend::RequireExtensionRaw(std::type_index key, const char* type_name) const {
  const void* ext = GetExtensionRaw(key);
  CHECK(ext != nullptr) << "Backend " << GetTypeName() << " (" << GetArchFamily() << ") requires extension "
                        << DemangleTypeName(type_name);
  return ext;
}

// ========== Serialization Helpers ==========

namespace {

// Serialize Mem to msgpack object
msgpack::object SerializeMem(const Mem& mem, msgpack::zone& zone) {
  std::map<std::string, msgpack::object> mem_map;
  mem_map["mem_type"] = msgpack::object(static_cast<int>(mem.GetMemType()), zone);
  mem_map["mem_size"] = msgpack::object(mem.GetMemSize(), zone);
  mem_map["alignment"] = msgpack::object(mem.GetAlignment(), zone);
  return msgpack::object(mem_map, zone);
}

// Serialize Core to msgpack object
msgpack::object SerializeCore(const Core& core, msgpack::zone& zone) {
  std::map<std::string, msgpack::object> core_map;
  core_map["core_type"] = msgpack::object(static_cast<int>(core.GetCoreType()), zone);

  // Serialize mems vector
  std::vector<msgpack::object> mems_vec;
  for (const auto& mem : core.GetMems()) {
    mems_vec.emplace_back(SerializeMem(mem, zone));
  }
  core_map["mems"] = msgpack::object(mems_vec, zone);

  return msgpack::object(core_map, zone);
}

// Serialize Cluster to msgpack object
msgpack::object SerializeCluster(const Cluster& cluster, msgpack::zone& zone) {
  std::map<std::string, msgpack::object> cluster_map;

  // Serialize core_counts map as array of [core, count] pairs
  std::vector<msgpack::object> cores_vec;
  for (const auto& [core, count] : cluster.GetCoreCounts()) {
    std::map<std::string, msgpack::object> entry;
    entry["core"] = SerializeCore(core, zone);
    entry["count"] = msgpack::object(count, zone);
    cores_vec.emplace_back(entry, zone);
  }
  cluster_map["cores"] = msgpack::object(cores_vec, zone);

  return msgpack::object(cluster_map, zone);
}

// Serialize Die to msgpack object
msgpack::object SerializeDie(const Die& die, msgpack::zone& zone) {
  std::map<std::string, msgpack::object> die_map;

  // Serialize cluster_counts map
  std::vector<msgpack::object> clusters_vec;
  for (const auto& [cluster, count] : die.GetClusterCounts()) {
    std::map<std::string, msgpack::object> entry;
    entry["cluster"] = SerializeCluster(cluster, zone);
    entry["count"] = msgpack::object(count, zone);
    clusters_vec.emplace_back(entry, zone);
  }
  die_map["clusters"] = msgpack::object(clusters_vec, zone);

  return msgpack::object(die_map, zone);
}

// Serialize SoC to msgpack object
msgpack::object SerializeSoC(const SoC& soc, msgpack::zone& zone) {
  std::map<std::string, msgpack::object> soc_map;

  // Serialize die_counts map
  std::vector<msgpack::object> dies_vec;
  for (const auto& [die, count] : soc.GetDieCounts()) {
    std::map<std::string, msgpack::object> entry;
    entry["die"] = SerializeDie(die, zone);
    entry["count"] = msgpack::object(count, zone);
    dies_vec.emplace_back(entry, zone);
  }
  soc_map["dies"] = msgpack::object(dies_vec, zone);

  // Serialize memory graph
  std::vector<msgpack::object> mem_graph_vec;
  for (const auto& [mem_space, neighbors] : soc.GetMemoryGraph()) {
    std::map<std::string, msgpack::object> edge_entry;
    edge_entry["from"] = msgpack::object(static_cast<int>(mem_space), zone);

    std::vector<msgpack::object> neighbors_vec;
    for (const auto& neighbor : neighbors) {
      neighbors_vec.emplace_back(static_cast<int>(neighbor), zone);
    }
    edge_entry["to"] = msgpack::object(neighbors_vec, zone);

    mem_graph_vec.emplace_back(edge_entry, zone);
  }
  soc_map["mem_graph"] = msgpack::object(mem_graph_vec, zone);

  return msgpack::object(soc_map, zone);
}

// Serialize Backend to bytes
std::vector<uint8_t> SerializeBackend(const Backend& backend) {
  msgpack::sbuffer buffer;
  msgpack::packer<msgpack::sbuffer> packer(buffer);

  msgpack::zone zone;

  // Create root object
  std::map<std::string, msgpack::object> root;
  root["type"] = msgpack::object(backend.GetTypeName(), zone);
  root["soc"] = SerializeSoC(backend.GetSoC(), zone);

  packer.pack(msgpack::object(root, zone));

  return std::vector<uint8_t>(buffer.data(), buffer.data() + buffer.size());
}

// ========== Deserialization Helpers ==========

// Deserialize Mem from msgpack object
Mem DeserializeMem(const msgpack::object& obj) {
  auto mem_map = obj.as<std::map<std::string, msgpack::object>>();

  auto mem_type = static_cast<ir::MemorySpace>(mem_map.at("mem_type").as<int>());
  auto mem_size = mem_map.at("mem_size").as<uint64_t>();
  auto alignment = mem_map.at("alignment").as<uint64_t>();

  return Mem(mem_type, mem_size, alignment);
}

// Deserialize Core from msgpack object
Core DeserializeCore(const msgpack::object& obj) {
  auto core_map = obj.as<std::map<std::string, msgpack::object>>();

  auto core_type = static_cast<ir::CoreType>(core_map.at("core_type").as<int>());

  std::vector<Mem> mems;
  auto mems_vec = core_map.at("mems").as<std::vector<msgpack::object>>();
  for (const auto& mem_obj : mems_vec) {
    mems.push_back(DeserializeMem(mem_obj));
  }

  return Core(core_type, std::move(mems));
}

// Deserialize Cluster from msgpack object
std::shared_ptr<const Cluster> DeserializeCluster(const msgpack::object& obj) {
  auto cluster_map = obj.as<std::map<std::string, msgpack::object>>();

  std::map<Core, int> core_counts;
  auto cores_vec = cluster_map.at("cores").as<std::vector<msgpack::object>>();
  for (const auto& entry_obj : cores_vec) {
    auto entry = entry_obj.as<std::map<std::string, msgpack::object>>();
    auto core = DeserializeCore(entry.at("core"));
    auto count = entry.at("count").as<int>();
    core_counts[core] = count;
  }

  return std::make_shared<Cluster>(std::move(core_counts));
}

// Deserialize Die from msgpack object
std::shared_ptr<const Die> DeserializeDie(const msgpack::object& obj) {
  auto die_map = obj.as<std::map<std::string, msgpack::object>>();

  std::map<Cluster, int> cluster_counts;
  auto clusters_vec = die_map.at("clusters").as<std::vector<msgpack::object>>();
  for (const auto& entry_obj : clusters_vec) {
    auto entry = entry_obj.as<std::map<std::string, msgpack::object>>();
    auto cluster = DeserializeCluster(entry.at("cluster"));
    auto count = entry.at("count").as<int>();
    cluster_counts[*cluster] = count;
  }

  return std::make_shared<Die>(std::move(cluster_counts));
}

// Deserialize SoC from msgpack object
std::shared_ptr<const SoC> DeserializeSoC(const msgpack::object& obj) {
  auto soc_map = obj.as<std::map<std::string, msgpack::object>>();

  std::map<Die, int> die_counts;
  auto dies_vec = soc_map.at("dies").as<std::vector<msgpack::object>>();
  for (const auto& entry_obj : dies_vec) {
    auto entry = entry_obj.as<std::map<std::string, msgpack::object>>();
    auto die = DeserializeDie(entry.at("die"));
    auto count = entry.at("count").as<int>();
    die_counts[*die] = count;
  }

  // Deserialize memory graph
  std::map<ir::MemorySpace, std::vector<ir::MemorySpace>> mem_graph;
  auto mem_graph_vec = soc_map.at("mem_graph").as<std::vector<msgpack::object>>();
  for (const auto& edge_obj : mem_graph_vec) {
    auto edge_entry = edge_obj.as<std::map<std::string, msgpack::object>>();
    auto from = static_cast<ir::MemorySpace>(edge_entry.at("from").as<int>());

    std::vector<ir::MemorySpace> neighbors;
    auto neighbors_vec = edge_entry.at("to").as<std::vector<msgpack::object>>();
    for (const auto& neighbor_obj : neighbors_vec) {
      neighbors.push_back(static_cast<ir::MemorySpace>(neighbor_obj.as<int>()));
    }

    mem_graph[from] = neighbors;
  }

  return std::make_shared<SoC>(std::move(die_counts), std::move(mem_graph));
}

}  // namespace

// ========== Backend Implementation ==========

void Backend::ExportToFile(const std::string& path) const {
  auto data = SerializeBackend(*this);
  std::ofstream file(path, std::ios::binary);
  CHECK(file) << "Failed to open file for writing: " + path;
  file.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(data.size()));
  CHECK(file) << "Failed to write to file: " + path;
}

std::unique_ptr<Backend> Backend::ImportFromFile(const std::string& path) {
  std::ifstream file(path, std::ios::binary);
  CHECK(file.is_open()) << "Failed to open file for reading: " + path;

  std::vector<uint8_t> data((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
  CHECK(!file.fail()) << "Failed to read from file: " + path;

  // Unpack msgpack data
  msgpack::object_handle oh = msgpack::unpack(reinterpret_cast<const char*>(data.data()), data.size());
  msgpack::object obj = oh.get();

  auto root = obj.as<std::map<std::string, msgpack::object>>();
  auto type_name = root.at("type").as<std::string>();
  auto soc = DeserializeSoC(root.at("soc"));

  // Use registry to create appropriate backend type
  return CreateBackendFromRegistry(type_name, soc);
}

std::vector<ir::MemorySpace> Backend::FindMemPath(ir::MemorySpace from, ir::MemorySpace to) const {
  if (from == to) {
    return {from};
  }

  const auto& mem_graph = soc_->GetMemoryGraph();

  // BFS to find shortest path
  std::queue<ir::MemorySpace> queue;
  std::unordered_map<ir::MemorySpace, ir::MemorySpace> parent;
  std::set<ir::MemorySpace> visited;

  queue.push(from);
  visited.insert(from);
  parent[from] = from;  // Mark root

  bool found = false;
  while (!queue.empty() && !found) {
    auto current = queue.front();
    queue.pop();

    auto it = mem_graph.find(current);
    if (it == mem_graph.end()) {
      continue;
    }

    for (auto neighbor : it->second) {
      if (visited.find(neighbor) == visited.end()) {
        visited.insert(neighbor);
        parent[neighbor] = current;
        queue.push(neighbor);

        if (neighbor == to) {
          found = true;
          break;
        }
      }
    }
  }

  CHECK(found) << "No path found from " << static_cast<int>(from) << " to " << static_cast<int>(to);

  // Reconstruct path
  std::vector<ir::MemorySpace> path;
  ir::MemorySpace current = to;
  while (current != from) {
    path.push_back(current);
    current = parent[current];
  }
  path.push_back(from);
  std::reverse(path.begin(), path.end());

  return path;
}

uint64_t Backend::GetMemSize(ir::MemorySpace mem_type) const {
  // Find the first memory of the requested type and return its size
  for (const auto& [die, die_count] : soc_->GetDieCounts()) {
    for (const auto& [cluster, cluster_count] : die.GetClusterCounts()) {
      for (const auto& [core, core_count] : cluster.GetCoreCounts()) {
        for (const auto& mem : core.GetMems()) {
          if (mem.GetMemType() == mem_type) {
            return mem.GetMemSize();
          }
        }
      }
    }
  }

  // Memory type not found in SoC
  return 0;
}

int Backend::GetCoreCount(ir::CoreType core_type) const {
  int total = 0;
  for (const auto& [die, die_count] : soc_->GetDieCounts()) {
    for (const auto& [cluster, cluster_count] : die.GetClusterCounts()) {
      for (const auto& [core, core_count] : cluster.GetCoreCounts()) {
        if (core.GetCoreType() == core_type) {
          total += core_count * cluster_count * die_count;
        }
      }
    }
  }
  return total;
}

uint64_t Backend::GetMemAlignment(ir::MemorySpace mem_type) const {
  for (const auto& [die, die_count] : soc_->GetDieCounts()) {
    for (const auto& [cluster, cluster_count] : die.GetClusterCounts()) {
      for (const auto& [core, core_count] : cluster.GetCoreCounts()) {
        for (const auto& mem : core.GetMems()) {
          if (mem.GetMemType() == mem_type) {
            return mem.GetAlignment();
          }
        }
      }
    }
  }
  return 0;
}

ir::MemoryAllocatorPolicyPtr Backend::CreateMemoryAllocatorPolicy() const {
  return std::make_unique<ir::DefaultMemoryAllocatorPolicy>();
}

// ========== Operator Registration ==========

BackendOpRegistryEntry Backend::RegisterOp(const std::string& op_name) {
  return BackendOpRegistryEntry(this, op_name);
}

void Backend::FinalizeOpRegistration(const std::string& op_name, BackendCodegenFunc func,
                                     std::optional<BackendPipeInferFunc> infer_pipe_func,
                                     std::optional<LayoutContractRule> layout_contract,
                                     std::optional<BackendOpValidateFunc> validate_func,
                                     std::optional<BackendScratchPlanFunc> scratch_plan_func,
                                     std::optional<BackendOpSupportFunc> check_support_func,
                                     std::optional<BackendOpAliasRuleFunc> alias_rule_func) {
  CHECK(backend_op_registry_.find(op_name) == backend_op_registry_.end())
      << "Operator '" << op_name << "' is already registered in this backend";
  if (layout_contract) {
    if (const auto* fixed = std::get_if<LayoutContract>(&*layout_contract)) {
      ValidateLayoutContract(op_name, *fixed);
    } else {
      CHECK(std::get<LayoutContractFunc>(*layout_contract))
          << "Missing layout resolver for '" << op_name << "'";
    }
  }
  backend_op_registry_[op_name] =
      BackendOpInfo{std::move(func),           std::move(infer_pipe_func),   std::move(layout_contract),
                    std::move(validate_func),  std::move(scratch_plan_func), std::move(check_support_func),
                    std::move(alias_rule_func)};
}

bool Backend::HasCapability(std::string_view capability_id) const {
  const auto descriptors = GetCapabilities();
  return std::any_of(descriptors.begin(), descriptors.end(),
                     [&](const auto& descriptor) { return descriptor.id == capability_id; });
}

void Backend::RegisterOpSupportRule(const std::string& op_name, BackendOpSupportFunc func) {
  CHECK(func && frontend_op_support_registry_.emplace(op_name, std::move(func)).second)
      << "Expected one nonempty frontend support rule for '" << op_name << "'";
}

OpSupportResult Backend::CheckLoweredOpSupport(const std::string& op_name, const ir::CallPtr&) const {
  return {OpSupportStatus::Unsupported, op_name + " is not supported on backend '" + GetTypeName() + "'"};
}

OpSupportResult Backend::ResolveOpSupport(const std::string& op_name, const ir::CallPtr& call) const {
  if (const auto* info = GetOpInfo(op_name)) {
    if (call && info->check_support_func) return (*info->check_support_func)(call);
    return {OpSupportStatus::Supported, ""};
  }
  const auto it = frontend_op_support_registry_.find(op_name);
  if (it != frontend_op_support_registry_.end()) return it->second(call);
  return CheckLoweredOpSupport(op_name, call);
}

OpSupportResult Backend::CheckOpSupport(const std::string& op_name) const {
  return ResolveOpSupport(op_name, nullptr);
}

OpSupportResult Backend::CheckOpSupport(const ir::CallPtr& call) const {
  if (!call || !call->op_) return {OpSupportStatus::Unknown, "call has no operator"};
  return ResolveOpSupport(call->op_->name_, call);
}

std::optional<OpAliasRule> Backend::GetOpAliasRule(const ir::CallPtr& call) const {
  if (!call || !call->op_) return std::nullopt;
  const auto* info = GetOpInfo(call->op_->name_);
  if (info && info->alias_rule_func) return (*info->alias_rule_func)(call);
  return std::nullopt;
}

std::optional<OpScratchPlan> Backend::PlanOpScratch(const std::string& op_name,
                                                    const OpScratchRequest& request) const {
  const auto* info = GetOpInfo(op_name);
  CHECK(info != nullptr) << "Operator '" << op_name << "' is not registered in this backend";
  if (!info->scratch_plan_func) return std::nullopt;
  return (*info->scratch_plan_func)(request);
}

const Backend::BackendOpInfo* Backend::GetOpInfo(const std::string& op_name) const {
  auto it = backend_op_registry_.find(op_name);
  if (it != backend_op_registry_.end()) {
    return &it->second;
  }
  return nullptr;
}

std::vector<std::string> Backend::GetRegisteredOpNames() const {
  std::vector<std::string> names;
  names.reserve(backend_op_registry_.size());
  for (const auto& entry : backend_op_registry_) {
    names.push_back(entry.first);
  }
  std::sort(names.begin(), names.end());
  return names;
}

bool Backend::HasLayoutContract(const std::string& op_name) const {
  const auto* info = GetOpInfo(op_name);
  return info && info->layout_contract.has_value();
}

namespace {

LayoutContract ResolveContract(const std::string& name, const LayoutContractRule& rule,
                               const LayoutContext& context) {
  if (const auto* fixed = std::get_if<LayoutContract>(&rule)) return *fixed;
  auto contract = std::get<LayoutContractFunc>(rule)(context);
  ValidateLayoutContract(name, contract);
  return contract;
}

}  // namespace

LayoutContract Backend::GetLayoutContract(const ir::CallPtr& call, const ir::TypePtr& assigned_result) const {
  CHECK(call && call->op_) << "A layout query requires a call with an operator";
  const auto& name = call->op_->name_;
  const auto* info = GetOpInfo(name);
  if (!info || !info->layout_contract) return {};
  const LayoutContext context{call, assigned_result};
  auto contract = ResolveContract(name, *info->layout_contract, context);
  for (const auto slot : context.GetSlots(ir::MemorySpace::Vec)) {
    for (const auto& signature : contract) {
      CHECK(FindLayoutExpr(signature, slot))
          << "Incomplete layout contract for '" << name << "' at Vec "
          << (slot.kind == LayoutSlot::Kind::Input ? "input " : "result ") << slot.index;
    }
  }
  // A registration may cover several overloads, optional scratch, or both
  // Vec and cube routes. Expose only the tile slots on the selected route.
  bool filtered = false;
  for (auto& signature : contract) {
    const auto end = std::remove_if(signature.begin(), signature.end(),
                                    [&](const auto& item) { return !context.GetTile(item.first); });
    if (end == signature.end()) continue;
    signature.erase(end, signature.end());
    filtered = true;
  }
  // Fixed signatures were validated at registration and generated ones at
  // resolution. Only dropping a slot can leave a dangling relation here.
  if (!filtered) return contract;
  contract.erase(std::remove_if(contract.begin(), contract.end(),
                                [](const auto& signature) { return signature.empty(); }),
                 contract.end());
  if (!contract.empty()) ValidateLayoutContract(name, contract);
  return contract;
}

std::optional<ir::TileLayout> Backend::GetInputTileLayout(const std::string& op_name,
                                                          size_t input_index) const {
  const auto* info = GetOpInfo(op_name);
  if (!info || !info->layout_contract) return std::nullopt;
  return RequiredFlatOrder(ResolveContract(op_name, *info->layout_contract, {}),
                           {LayoutSlot::Kind::Input, input_index, ir::MemorySpace::Vec});
}

namespace {

std::optional<ir::MemorySpace> GetTypeMemorySpace(const ir::TypePtr& type) {
  if (!type) return std::nullopt;
  const auto shaped = ir::As<ir::ShapedType>(type);
  return shaped ? shaped->GetMemorySpace() : std::nullopt;
}

void CollectPipeMemorySpaces(const ir::TypePtr& type, std::vector<ir::MemorySpace>* spaces) {
  if (!type || spaces == nullptr) return;
  if (const auto space = GetTypeMemorySpace(type)) {
    spaces->push_back(*space);
    return;
  }
  if (const auto tuple = ir::As<ir::TupleType>(type)) {
    for (const ir::TypePtr& element : tuple->types_) CollectPipeMemorySpaces(element, spaces);
  }
}

std::optional<ir::MemorySpace> UniquePipeMemorySpace(std::vector<ir::MemorySpace> spaces) {
  if (spaces.empty()) return std::nullopt;
  std::sort(spaces.begin(), spaces.end());
  spaces.erase(std::unique(spaces.begin(), spaces.end()), spaces.end());
  return spaces.size() == 1 ? std::optional<ir::MemorySpace>(spaces.front()) : std::nullopt;
}

bool IsL0Memory(ir::MemorySpace space) {
  return space == ir::MemorySpace::Left || space == ir::MemorySpace::Right || space == ir::MemorySpace::Acc ||
         space == ir::MemorySpace::Bias || space == ir::MemorySpace::LeftScale ||
         space == ir::MemorySpace::RightScale || space == ir::MemorySpace::Scaling;
}

bool HasDirectMemoryRoute(const Backend& backend, ir::MemorySpace source, ir::MemorySpace destination) {
  const auto& graph = backend.GetSoC().GetMemoryGraph();
  const auto outgoing = graph.find(source);
  return outgoing != graph.end() &&
         std::find(outgoing->second.begin(), outgoing->second.end(), destination) != outgoing->second.end();
}

std::optional<ir::PipeType> InferTransferPipe(const Backend& backend, ir::MemorySpace source,
                                              ir::MemorySpace destination) {
  using Pipe = ir::PipeType;
  if (!HasDirectMemoryRoute(backend, source, destination)) return std::nullopt;

  if (source == ir::MemorySpace::DDR &&
      (destination == ir::MemorySpace::Vec || destination == ir::MemorySpace::Mat)) {
    return Pipe::MTE2;
  }
  if ((source == ir::MemorySpace::Vec || source == ir::MemorySpace::Mat) &&
      destination == ir::MemorySpace::DDR) {
    return Pipe::MTE3;
  }
  if (source == ir::MemorySpace::Acc &&
      (destination == ir::MemorySpace::DDR || destination == ir::MemorySpace::Mat ||
       destination == ir::MemorySpace::Vec)) {
    return Pipe::FIX;
  }
  if (source == ir::MemorySpace::Mat && destination == ir::MemorySpace::Scaling) return Pipe::FIX;
  if (source == ir::MemorySpace::Mat && IsL0Memory(destination)) return Pipe::MTE1;
  // A5's memory graph contains Vec->Mat; A2/A3's does not. PTOAS lowers
  // the A5 V2C insertion route on MTE3.
  if (source == ir::MemorySpace::Vec && destination == ir::MemorySpace::Mat) return Pipe::MTE3;
  return std::nullopt;
}

std::optional<ir::PipeType> InferCommonPtoPipe(const Backend& backend, const ir::CallPtr& call) {
  using Pipe = ir::PipeType;

  std::vector<ir::MemorySpace> result_spaces;
  CollectPipeMemorySpaces(call->GetType(), &result_spaces);
  const std::optional<ir::MemorySpace> result_space = UniquePipeMemorySpace(std::move(result_spaces));

  if (const auto scale = ir::GetFixpipeScaleOperand(call)) {
    // Scaling supplies control words; only the accumulator is transferred.
    const bool peer = ir::IsOp(call, "tile.tpush_to_aiv_direct");
    const auto destination =
        peer ? ir::MemorySpace::Vec
             : (ir::IsOp(call, "tile.store") ? ir::MemorySpace::DDR : ir::MemorySpace::Mat);
    const auto actual_destination = peer ? GetTypeMemorySpace(call->args_[1]->GetType()) : result_space;
    const size_t acc_index = ir::IsOp(call, "tile.assemble") ? 1 : 0;
    if (actual_destination != destination ||
        GetTypeMemorySpace(call->args_[acc_index]->GetType()) != ir::MemorySpace::Acc ||
        GetTypeMemorySpace(scale->GetType()) != ir::MemorySpace::Scaling ||
        !HasDirectMemoryRoute(backend, ir::MemorySpace::Mat, ir::MemorySpace::Scaling)) {
      return std::nullopt;
    }
    return InferTransferPipe(backend, ir::MemorySpace::Acc, destination);
  }

  std::vector<ir::MemorySpace> input_spaces;
  for (const ir::ExprPtr& argument : call->args_) {
    if (const auto space = GetTypeMemorySpace(argument->GetType())) {
      input_spaces.push_back(*space);
    }
  }

  if (ir::IsOp(call, "tile.move")) {
    if (!result_space || input_spaces.size() != 1) return std::nullopt;
    const ir::MemorySpace source = input_spaces.front();
    if (source == *result_space && source != ir::MemorySpace::DDR && source != ir::MemorySpace::ScalarLocal) {
      // PTOAS executes same-space TMOV on the Vector pipe, including the
      // materialized same-L0 moves used by yield repair.
      return Pipe::V;
    }
    return InferTransferPipe(backend, source, *result_space);
  }

  if (result_space && *result_space == ir::MemorySpace::ScalarLocal) return Pipe::S;

  if (result_space && *result_space != ir::MemorySpace::DDR) {
    if (std::find(input_spaces.begin(), input_spaces.end(), ir::MemorySpace::DDR) != input_spaces.end()) {
      return InferTransferPipe(backend, ir::MemorySpace::DDR, *result_space);
    }
    std::vector<ir::MemorySpace> transfer_sources;
    for (ir::MemorySpace memory : input_spaces) {
      if (memory != ir::MemorySpace::DDR && memory != ir::MemorySpace::ScalarLocal &&
          memory != *result_space) {
        transfer_sources.push_back(memory);
      }
    }
    if (const auto source = UniquePipeMemorySpace(std::move(transfer_sources))) {
      if (const auto pipe = InferTransferPipe(backend, *source, *result_space)) return pipe;
    }
    const bool all_ub = *result_space == ir::MemorySpace::Vec &&
                        std::all_of(input_spaces.begin(), input_spaces.end(), [](ir::MemorySpace memory) {
                          return memory == ir::MemorySpace::Vec || memory == ir::MemorySpace::ScalarLocal;
                        });
    if (all_ub) return Pipe::V;
    const bool all_l0 =
        IsL0Memory(*result_space) && std::all_of(input_spaces.begin(), input_spaces.end(),
                                                 [](ir::MemorySpace memory) { return IsL0Memory(memory); });
    if (all_l0) return Pipe::M;
  }

  if (result_space && *result_space == ir::MemorySpace::DDR) {
    std::vector<ir::MemorySpace> local_inputs;
    for (ir::MemorySpace memory : input_spaces) {
      if (memory != ir::MemorySpace::DDR && memory != ir::MemorySpace::ScalarLocal) {
        local_inputs.push_back(memory);
      }
    }
    if (const auto source = UniquePipeMemorySpace(std::move(local_inputs))) {
      return InferTransferPipe(backend, *source, ir::MemorySpace::DDR);
    }
  }
  return std::nullopt;
}

}  // namespace

ir::PipeType Backend::InferPipe(const ir::CallPtr& call) const {
  CHECK(call != nullptr) << "InferPipe received null call";
  CHECK(call->op_ != nullptr) << "InferPipe received call with null op";
  if (const auto exact = TryInferPipe(call)) return *exact;

  // Legacy fallback for callers that do not require an exact hardware premise.
  bool has_tile = false;
  for (const auto& arg : call->args_) {
    if (auto tile = ir::As<ir::TileType>(arg->GetType())) {
      auto memory_space = tile->GetMemorySpace();
      if (!memory_space.has_value() || *memory_space != ir::MemorySpace::Vec) {
        return ir::PipeType::S;
      }
      has_tile = true;
    }
  }
  return has_tile ? ir::PipeType::V : ir::PipeType::S;
}

std::optional<ir::PipeType> Backend::TryInferPipe(const ir::CallPtr& call) const {
  CHECK(call != nullptr) << "TryInferPipe received null call";
  CHECK(call->op_ != nullptr) << "TryInferPipe received call with null op";
  const auto& registry = ir::OpRegistry::GetInstance();
  if (registry.IsRegistered(call->op_->name_) &&
      registry.GetEntry(call->op_->name_).GetExecutionMemoryAccessEvidence() ==
          ir::ExecutionMemoryAccessEvidence::NoAccess) {
    return std::nullopt;
  }
  const auto* info = GetOpInfo(call->op_->name_);
  if (info && info->infer_pipe_func) return (*info->infer_pipe_func)(call);
  return InferCommonPtoPipe(*this, call);
}

// ========== BackendOpRegistryEntry Implementation ==========

BackendOpRegistryEntry& BackendOpRegistryEntry::f_codegen(BackendCodegenFunc func) {
  CHECK(!codegen_func_.has_value()) << "Codegen function already set for op '" << op_name_ << "'";
  codegen_func_ = std::move(func);
  return *this;
}

BackendOpRegistryEntry& BackendOpRegistryEntry::f_infer_pipe(BackendPipeInferFunc func) {
  CHECK(!infer_pipe_func_.has_value()) << "Infer pipe function already set for op '" << op_name_ << "'";
  infer_pipe_func_ = std::move(func);
  return *this;
}

BackendOpRegistryEntry& BackendOpRegistryEntry::f_validate(BackendOpValidateFunc func) {
  CHECK(!validate_func_ && func) << "Expected one nonempty validator for op '" << op_name_ << "'";
  validate_func_ = std::move(func);
  return *this;
}

BackendOpRegistryEntry& BackendOpRegistryEntry::f_check_support(BackendOpSupportFunc func) {
  CHECK(!check_support_func_ && func)
      << "Expected one nonempty check support callback for op '" << op_name_ << "'";
  check_support_func_ = std::move(func);
  return *this;
}

BackendOpRegistryEntry& BackendOpRegistryEntry::f_alias_rule(BackendOpAliasRuleFunc func) {
  CHECK(!alias_rule_func_ && func) << "Expected one nonempty alias rule callback for op '" << op_name_ << "'";
  alias_rule_func_ = std::move(func);
  return *this;
}

BackendOpRegistryEntry& BackendOpRegistryEntry::f_plan_scratch(BackendScratchPlanFunc func) {
  CHECK(!scratch_plan_func_ && func) << "Expected one nonempty scratch planner for op '" << op_name_ << "'";
  scratch_plan_func_ = std::move(func);
  return *this;
}

BackendOpRegistryEntry& BackendOpRegistryEntry::set_layout_contract(LayoutContract contract) {
  CHECK(!layout_contract_) << "Duplicate layout contract for '" << op_name_ << "'";
  ValidateLayoutContract(op_name_, contract);
  layout_contract_.emplace(std::move(contract));
  return *this;
}

BackendOpRegistryEntry& BackendOpRegistryEntry::set_layout_contract(LayoutContractFunc resolve) {
  CHECK(!layout_contract_) << "Duplicate layout contract for '" << op_name_ << "'";
  CHECK(resolve) << "Missing layout resolver for '" << op_name_ << "'";
  layout_contract_.emplace(std::move(resolve));
  return *this;
}

BackendOpRegistryEntry::~BackendOpRegistryEntry() {
  if (backend_ && codegen_func_.has_value() && std::uncaught_exceptions() == 0) {
    backend_->FinalizeOpRegistration(op_name_, std::move(*codegen_func_), std::move(infer_pipe_func_),
                                     std::move(layout_contract_), std::move(validate_func_),
                                     std::move(scratch_plan_func_), std::move(check_support_func_),
                                     std::move(alias_rule_func_));
  }
}

}  // namespace backend
}  // namespace pypto
