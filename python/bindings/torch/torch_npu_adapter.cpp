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

// Optional Torch queue bridge using Simpler's same-build native submission interface.
#include <acl/acl.h>
#include <c10/util/intrusive_ptr.h>
#include <nanobind/nanobind.h>
#include <nanobind/stl/vector.h>
#include <torch/csrc/Storage.h>
#include <torch/csrc/autograd/python_variable.h>
#include <torch_npu/csrc/core/npu/NPUCachingAllocator.h>
#include <torch_npu/csrc/core/npu/NPUFormat.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/core/npu/sys_ctrl/npu_sys_ctrl.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include <unistd.h>

#include <cstdint>
#include <memory>
#include <string>
#include <unordered_set>

#include "pypto/core/error.h"
#include "worker/native_storage.h"
#include "worker/native_submission.h"

namespace nb = nanobind;
namespace {
void Require(bool condition, const char* message) {
  if (!condition) throw pypto::ValueError(message);
}

void CheckAcl(aclError result, const char* operation) {
  if (result != ACL_SUCCESS) {
    throw pypto::RuntimeError(std::string(operation) + " failed with ACL error " + std::to_string(result));
  }
}

bool FrameworkAlive() { return c10_npu::NpuSysCtrl::GetInstance().GetInitFlag(); }

uintptr_t BorrowContext(int32_t device_id) {
  Require(FrameworkAlive(), "Cannot borrow a context after torch_npu teardown");
  int32_t current = -1;
  aclrtContext context = nullptr;
  CheckAcl(aclrtGetDevice(&current), "aclrtGetDevice");
  Require(current == device_id, "Kernel lifecycle must borrow the current torch NPU device");
  CheckAcl(aclrtGetCurrentContext(&context), "aclrtGetCurrentContext");
  Require(context != nullptr, "Cannot borrow the current torch NPU context");
  return reinterpret_cast<uintptr_t>(context);
}

void BindContext(uintptr_t context) {
  Require(FrameworkAlive() && context != 0, "Kernel lifecycle cannot use a torn-down framework context");
  CheckAcl(aclrtSetCurrentContext(reinterpret_cast<aclrtContext>(context)), "aclrtSetCurrentContext");
}

c10_npu::NPUStream CallStream(int64_t stream_id, int32_t device_id) {
  auto stream = c10_npu::getCurrentNPUStream(device_id);
  Require(stream.id() == stream_id, "Kernel frame is not on the current NPU stream");
  return stream;
}

// Query without draining Torch's host queue. Graph entry/exit belongs to Torch.
aclmdlRI CaptureModel(aclrtStream stream) {
  aclmdlRICaptureStatus status{};
  aclmdlRI model = nullptr;
  CheckAcl(aclmdlRICaptureGetInfo(stream, &status, &model), "aclmdlRICaptureGetInfo");
  Require(status == ACL_MODEL_RI_CAPTURE_STATUS_NONE || status == ACL_MODEL_RI_CAPTURE_STATUS_ACTIVE,
          "Kernel call encountered an invalidated graph capture");
  Require(status != ACL_MODEL_RI_CAPTURE_STATUS_ACTIVE || model != nullptr,
          "Active kernel capture has no ACL model identity");
  return status == ACL_MODEL_RI_CAPTURE_STATUS_ACTIVE ? model : nullptr;
}

// The capsule and each accepted Worker registration own independent references.
// Simpler copies the descriptor, so its callbacks must not depend on the capsule.
void RetainStorage(void* context) noexcept {
  c10::raw::intrusive_ptr::incref(static_cast<c10::StorageImpl*>(context));
}

void ReleaseStorage(void* context) noexcept {
  c10::raw::intrusive_ptr::decref(static_cast<c10::StorageImpl*>(context));
}

// Held by the session source, never by the framework queue callback. A storage
// reference alone does not freeze its allocation: resize_ can replace the data.
class StorageLease {
 public:
  StorageLease(nb::handle object, uintptr_t base, size_t bytes, int32_t device)
      : storage_(Unpack(object)), base_(base), bytes_(bytes) {
    Require(storage_.device_type() == c10::DeviceType::PrivateUse1 && storage_.device().index() == device,
            "Kernel storage must belong to the session NPU");
    CheckSpan();
  }

  void Validate(nb::handle object, uintptr_t pointer) const {
    Require(THPVariable_Check(object.ptr()), "Kernel arguments must be torch tensors");
    const auto& tensor = THPVariable_Unpack(object.ptr());
    Require(tensor.storage().unsafeGetStorageImpl() == storage_.unsafeGetStorageImpl(),
            "Kernel tensor storage owner changed before enqueue");
    CheckSpan();
    Require(reinterpret_cast<uintptr_t>(tensor.data_ptr()) == pointer,
            "Kernel tensor view changed before enqueue");
  }

  nb::capsule NativeOwner(uint64_t generation) const {
    CheckSpan();
    auto descriptor = std::make_unique<SimplerNativeStorage>(SimplerNativeStorage{
        base_, bytes_, static_cast<uint64_t>(getpid()), generation, storage_.device().index(),
        storage_.unsafeGetStorageImpl(), RetainStorage, ReleaseStorage});
    nb::capsule capsule(descriptor.get(), SIMPLER_NATIVE_STORAGE_CAPSULE, [](void* ptr) noexcept {
      auto* owner = static_cast<SimplerNativeStorage*>(ptr);
      ReleaseStorage(owner->context);
      delete owner;
    });
    RetainStorage(descriptor->context);
    descriptor.release();
    return capsule;
  }

 private:
  static c10::Storage Unpack(nb::handle object) {
    Require(THPStorage_CheckExact(object.ptr()), "Kernel lease requires an untyped Torch storage");
    return THPStorage_Unpack(object.ptr());
  }

  void CheckSpan() const {
    Require(base_ != 0 && bytes_ != 0 && reinterpret_cast<uintptr_t>(storage_.data()) == base_ &&
                storage_.nbytes() == bytes_,
            "Kernel storage span differs from the call frame");
  }

  c10::Storage storage_;
  uintptr_t base_;
  size_t bytes_;
};

// Python owners stay in PendingTicket. Queue copies and destruction own only
// NativeSubmissionRef, whose entire lifetime is independent of Python/GIL.
void Enqueue(nb::list objects, int64_t stream_id, int32_t device_id, uintptr_t context,
             nb::handle native_handle) {
  auto* api = static_cast<SimplerNativeSubmission*>(
      PyCapsule_GetPointer(native_handle.ptr(), SIMPLER_NATIVE_SUBMISSION_CAPSULE));
  if (api == nullptr) throw nb::python_error();
  NativeSubmissionRef submission(*api);
  auto stream = CallStream(stream_id, device_id);
  Require(BorrowContext(device_id) == context, "Kernel borrowed context changed before enqueue");
  std::unordered_set<const c10::StorageImpl*> recorded;
  for (auto object : objects) {
    Require(THPVariable_Check(object.ptr()), "Kernel arguments must be torch tensors");
    const at::Tensor& tensor = THPVariable_Unpack(object.ptr());
    Require(tensor.device().type() == c10::DeviceType::PrivateUse1 && tensor.device().index() == device_id &&
                tensor.is_contiguous(),
            "Kernel tensors must be contiguous on the current NPU device");
    const auto& storage = tensor.storage();
    if (recorded.insert(storage.unsafeGetStorageImpl()).second) {
      c10_npu::NPUCachingAllocator::recordStream(storage.data_ptr(), stream);
    }
  }
  nb::gil_scoped_release release;
  at_npu::native::OpCommand::RunOpApiV2("PyPTOKernel", [submission]() -> int {
    try {
      submission.submit();
    } catch (...) {
      // Preserve Torch's operator-failure channel: discard later consumers of
      // unwritten outputs. Simpler retains the original error for retirement.
      return -1;
    }
    return 0;
  });
}
}  // namespace

NB_MODULE(_torch_npu, m) {
  nb::class_<StorageLease>(m, "StorageLease")
      .def(nb::init<nb::handle, uintptr_t, size_t, int32_t>())
      .def("native_owner", &StorageLease::NativeOwner)
      .def("validate", &StorageLease::Validate);
  m.def("enqueue", &Enqueue);
  m.def("retain_stream", [](int64_t stream_id, int32_t device_id) {
    // Observation can run on the lifecycle thread, whose current stream is unrelated.
    return nb::cpp_function([stream = CallStream(stream_id, device_id)]() {
      return reinterpret_cast<uintptr_t>(stream.stream(false));
    });
  });
  m.def("caller_stream", [](int64_t stream_id, int32_t device_id) {
    // false avoids draining the host queue before preparation/admission.
    return reinterpret_cast<uintptr_t>(CallStream(stream_id, device_id).stream(false));
  });
  m.def("framework_alive", &FrameworkAlive);
  m.def("borrow_context", &BorrowContext);
  m.def("bind_context", &BindContext);
  // Intentionally survive interpreter finalization if safe cleanup failed.
  m.def("retain_until_exit", [](nb::object owner) { Py_INCREF(owner.ptr()); });
  m.def("check_call", [](int64_t stream_id, int32_t device_id) {
    return CaptureModel(CallStream(stream_id, device_id).stream(false)) != nullptr;
  });
  m.def("capture_model", [](int64_t stream_id, int32_t device_id) {
    return reinterpret_cast<uintptr_t>(CaptureModel(CallStream(stream_id, device_id).stream(false)));
  });
  m.def("recording_on_stream", [](uintptr_t retained_stream) {
    return CaptureModel(reinterpret_cast<aclrtStream>(retained_stream)) != nullptr;
  });
  m.def("storage_shape", [](nb::handle object) {
    Require(THPVariable_Check(object.ptr()), "Storage shape requires a torch tensor");
    const at::Tensor& tensor = THPVariable_Unpack(object.ptr());
    Require(tensor.device().type() == c10::DeviceType::PrivateUse1, "Storage shape requires an NPU tensor");
    return at_npu::native::get_npu_storage_sizes(tensor);
  });
}
