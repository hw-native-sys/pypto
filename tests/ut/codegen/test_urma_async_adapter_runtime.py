# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Verify generated URMA async transfer adapters with device headers and host stubs."""

import os
import shutil
import subprocess

import pypto.language as pl
import pypto.language.distributed as pld
import pytest
from pypto.backend import pto_backend
from pypto.backend.pto_backend import (
    _URMA_ERROR_HELPER,
    _URMA_EVENT_ADAPTER,
    _URMA_SESSION_ADAPTER,
    _URMA_TRANSFER_INCLUDE,
    _generate_urma_transfer_adapter,
)
from pypto.ir.pass_manager import OptimizationStrategy, PassManager
from pypto.pypto_core import backend, passes


@pytest.fixture
def deferred_get_program():
    @pl.program
    class DeferredGet:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(
            self,
            src: pld.DistributedTensor[[32], pl.FP32],
            dst: pl.InOut[pl.Tensor[[32], pl.FP32]],
            peer: pl.Scalar[pl.INT32],
        ):
            session = pld.system.make_session(pld.get_comm_ctx(src))
            _dst, event = pld.tensor.get_async_event(dst, peer, src, session)
            pld.system.defer_wait_event(event, session)

    return DeferredGet


@pytest.fixture
def lowered_deferred_get_program(deferred_get_program):
    backend.set_backend_type(backend.BackendType.Ascend950)
    return PassManager.get_strategy(OptimizationStrategy.Default).run_passes(deferred_get_program)


def test_urma_deferred_get_adapter_uses_target_scratch_bytes(lowered_deferred_get_program):
    spec = backend.get_ascend_urma_spec()
    assert spec is not None
    func = lowered_deferred_get_program.get_function("kernel")
    assert func is not None
    adapter = _generate_urma_transfer_adapter(func)
    assert "__PYPTO_WQE_BYTES__" not in adapter
    assert f"pto::Tile<pto::TileType::Vec, uint8_t, 1, {spec.wqe_scratch_bytes}," in adapter
    assert "pypto_urma_deferred_get_f32" in adapter


def test_urma_deferred_get_adapter_requires_urma_spec(lowered_deferred_get_program):
    backend.reset_for_testing()
    backend.set_backend_type(backend.BackendType.Ascend910)
    func = lowered_deferred_get_program.get_function("kernel")
    assert func is not None
    with pytest.raises(ValueError, match="URMA event transfer adapter requires an Ascend URMA specification"):
        _generate_urma_transfer_adapter(func)


def test_generate_urma_deferred_get_wrapper(lowered_deferred_get_program, tmp_path, monkeypatch):
    spec = backend.get_ascend_urma_spec()
    assert spec is not None

    def compile_stub(pto_code, name, *_args, **_kwargs):
        assert "func.call @pypto_urma_deferred_get_f32(" in pto_code
        return f"__global__ AICORE void {name}() {{}}"

    monkeypatch.setattr(pto_backend, "_compile_pto_module", compile_stub)
    files = pto_backend.generate(lowered_deferred_get_program, str(tmp_path), skip_ptoas=False)
    cpp = files["kernels/aiv/kernel.cpp"]
    assert "__PYPTO_WQE_BYTES__" not in cpp
    assert f"pto::Tile<pto::TileType::Vec, uint8_t, 1, {spec.wqe_scratch_bytes}," in cpp
    assert "PyptoUrmaScratch /* keep UB live */" in cpp
    assert 'extern "C" { static __aicore__ void pypto_urma_deferred_get_f32(' in cpp


def test_urma_deferred_get_adapter_compiles_with_host_stubs(lowered_deferred_get_program, tmp_path):
    compiler = shutil.which("c++")
    if compiler is None:
        pytest.skip("A C++ compiler is required")
    func = lowered_deferred_get_program.get_function("kernel")
    assert func is not None
    # Enable the adapter and instantiate its template through the generated f32 wrapper.
    preamble = """\
#include <cstdint>
#define __aicore__
#define __gm__
#define __CPU_SIM
#define PTO_URMA_SUPPORTED
constexpr int SIMPLER_ERROR_NONE = 0;
constexpr int SIMPLER_ERROR_ASYNC_COMPLETION_INVALID = 1;
struct AsyncCtx { int32_t* completion_error_code{}; };
AsyncCtx get_async_ctx(int64_t*);
struct CommContext { uint32_t rankNum, rankId; uint64_t windowsIn[2], winSize; };
struct Workspace { uint64_t addr; };
enum class CommWorkspaceKind { URMA };
template <CommWorkspaceKind> Workspace& comm_workspace(CommContext&);
namespace simpler::urma { bool valid_domain_workspace(const Workspace&); }
namespace pto2::detail {
void defer_error(AsyncCtx&, int);
void defer_flush(AsyncCtx&);
}
namespace simpler::urma {
template <typename T> T* peer_mr_ptr(uint8_t*, uint32_t, uint64_t);
}
namespace pto {
enum class TileType { Vec };
enum class BLayout { RowMajor };
template <TileType, typename T, int, int, BLayout, int, int> struct Tile {};
constexpr int DYNAMIC = -1;
template <int... D> struct Shape { template <typename... A> Shape(A...) {} };
template <int... D> struct Stride { template <typename... A> Stride(A...) {} };
template <typename T, typename S, typename R> struct GlobalTensor { GlobalTensor(T*, S, R) {} };
}
namespace pto::comm {
enum class DmaEngine { URMA };
enum class AsyncSubmitMode { IMMEDIATE, DEFER, DEFER_AND_SUBMIT };
namespace urma { enum class UrmaCqePolicy { NoCqe = 0, OneCqe = 1, Final = 2 }; }
struct AsyncSession;
struct AsyncEvent { bool postFailed; static AsyncEvent Failed(DmaEngine); };
struct AsyncSession {
  bool valid;
  struct { struct { uint32_t qpCount; urma::UrmaCqePolicy cqePolicy; } urma; } cfg;
  AsyncSubmitMode submitMode;
  uint32_t batchSize;
  uint32_t qpIdxBase;
  uint8_t* contextGm;
};
template <DmaEngine, typename T>
AsyncEvent TGET_ASYNC(T&, T&, AsyncSession&, uint32_t);
template <DmaEngine, typename T>
AsyncEvent TPUT_ASYNC(T&, T&, AsyncSession&, uint32_t);
}
namespace simpler::urma {
bool wait_native_event(AsyncCtx&, const pto::comm::AsyncSession&, const pto::comm::AsyncEvent&);
}
struct Request {};
template <typename D, typename S> Request UrmaTget(const D&, const S&, uint8_t*, uint32_t);
template <typename D, typename S> Request UrmaTput(const D&, const S&, uint8_t*, uint32_t);
void send_request_entry(AsyncCtx&, Request, pto::comm::AsyncSession&);
"""
    source = tmp_path / "urma_deferred_get_adapter.cpp"
    source.write_text(preamble + _generate_urma_transfer_adapter(func))
    result = subprocess.run(
        [compiler, "-std=c++17", "-fsyntax-only", str(source)], capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stderr


@pytest.fixture
def transfer_func():
    @pl.program
    class P:
        @pl.function(type=pl.FunctionType.AIV)
        def exchange(
            self,
            dst: pld.DistributedTensor[[16, 64], pl.FP32],
            src: pld.DistributedTensor[[16, 64], pl.FP32],
            peer: pl.Scalar[pl.INT32],
        ):
            _out = pld.tensor.put_async(dst, peer=peer, src=src, engine=pld.CommEngine.URMA)
            _back = pld.tensor.get_async(dst, peer=peer, src=src, engine=pld.CommEngine.URMA)

    func = P.get_function("exchange")
    assert func is not None
    return func


@pytest.mark.parametrize("checks", [False, True])
def test_urma_group_keeps_event_validation(
    tmp_path, monkeypatch, transfer_func, lowered_deferred_get_program, checks
):
    """Each translation unit contains all siblings' helpers. Only tensor guards vary."""
    deferred_get = lowered_deferred_get_program.get_function("kernel")
    assert deferred_get is not None
    monkeypatch.setattr(pto_backend, "_compile_pto_module", lambda *args, **kwargs: "")
    files = {}
    options = pto_backend._PTOASOptions(urma_debug_checks=checks)
    with passes.PassContext([], urma_debug_checks=not checks):
        pto_backend._emit_group_output(
            files, "mixed", [transfer_func, deferred_get], "module {}", str(tmp_path), False, options
        )
    assert len(files) == 2
    for source in files.values():
        for op in ("put", "get"):
            assert source.count(f"void pypto_urma_{op}_async_f32(") == 1
        assert ("dst_extent" in source) is checks
        assert source.count("void pypto_urma_deferred_get_f32(") == 1
        assert "nbytes > (256LL << 20)" in source
        assert "pypto_urma_fail(async, SIMPLER_ERROR_ASYNC_COMPLETION_INVALID)" in source


@pytest.mark.parametrize("checks", [False, True])
@pytest.mark.parametrize("runtime_name", ["tensormap_and_ringbuffer", "host_build_graph"])
def test_urma_adapter_compiles_with_a5_runtime(tmp_path, runtime_name, checks):
    if not os.environ.get("ASCEND_HOME_PATH"):
        pytest.skip("A5 device compilation requires CANN (ASCEND_HOME_PATH)")
    pytest.importorskip("simpler_setup")
    pto_isa_root = os.environ.get("PTO_ISA_ROOT")
    if not pto_isa_root or not os.path.isdir(pto_isa_root):
        pytest.skip("PTO_ISA_ROOT is not available")
    from pypto.runtime.kernel_compiler import KernelCompiler  # noqa: PLC0415

    @pl.program
    class P:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(
            self,
            dst: pld.DistributedTensor[[16, 64], pl.FP32],
            src: pld.DistributedTensor[[16, 64], pl.FP32],
            peer: pl.Scalar[pl.INT32],
        ):
            session = pld.system.make_session(pld.get_comm_ctx(src))
            _tile, get_event = pld.tensor.get_async_event(dst, peer, src, session)
            _view, put_event = pld.tensor.put_async_event(src, peer, dst, session)
            pld.system.defer_wait_event(get_event, session)
            pld.system.defer_wait_event(put_event, session)
            _out = pld.tensor.put_async(dst, peer=peer, src=src, engine=pld.CommEngine.URMA)
            _back = pld.tensor.get_async(dst, peer=peer, src=src, engine=pld.CommEngine.URMA)

    backend.set_backend_type(backend.BackendType.Ascend950)
    func = PassManager.get_strategy(OptimizationStrategy.Default).run_passes(P).get_function("kernel")
    assert func is not None
    adapter = _generate_urma_transfer_adapter(func, urma_debug_checks=checks)
    assert "pypto_urma_put_async_f32" in adapter
    assert "pypto_urma_get_async_f32" in adapter
    assert "pypto_urma_transfer_impl" not in adapter
    assert ("dst_extent" in adapter) is checks
    assert adapter.count("void pypto_urma_fail(") == 1  # Shared with event transfers.

    source = tmp_path / "urma_adapter.cpp"
    source.write_text(
        "#include <pto/pto-inst.hpp>\n"
        + _URMA_TRANSFER_INCLUDE
        + adapter
        + '\nextern "C" __aicore__ void kernel_entry(__gm__ int64_t* args) {\n'
        + "  pto::comm::AsyncSession session{};\n"
        + "  pypto_urma_deferred_get_f32(args, args, session, PyptoUrmaScratch{}, nullptr, nullptr, 0, 0);\n"
        + "  pypto_urma_deferred_put_f32(args, args, session, PyptoUrmaScratch{}, nullptr, nullptr, 0, 0);\n"
        # Runtime operands keep both submission paths live under optimization.
        + "  auto* comm = reinterpret_cast<__gm__ int64_t*>(args[0]);\n"
        + "  auto* dst = reinterpret_cast<__gm__ float*>(args[1]);\n"
        + "  auto* src = reinterpret_cast<__gm__ float*>(args[2]);\n"
        + "  pypto_urma_put_async_f32(args, comm, dst, src, 0, 0, args[3], args[4], 4096, 4096);\n"
        + "  pypto_urma_get_async_f32(args, comm, src, dst, 0, 0, args[3], args[4], 4096, 4096);\n"
        + "}\n"
    )
    binary = KernelCompiler("a5").compile_incore(
        str(source),
        runtime_name=runtime_name,
        pto_isa_root=pto_isa_root,
    )
    assert binary


@pytest.mark.parametrize("checks", [False, True])
def test_urma_adapter_accepts_local_memory_outside_remote_domain(tmp_path, transfer_func, checks):
    """Execute the generated guards with CPU stubs; keep endpoint/window bounds."""
    compiler = shutil.which("c++")
    if compiler is None:
        pytest.skip("A C++ compiler is required")
    preamble = r"""
#include <cassert>
#include <cstdint>
#define __aicore__
#define __gm__
#define __CPU_SIM
#define PTO_URMA_SUPPORTED
constexpr int SIMPLER_ERROR_NONE = 0;
constexpr int SIMPLER_ERROR_ASYNC_COMPLETION_INVALID = 1;
constexpr int PIPE_ALL = 0;
int errors = 0, submissions = 0, flushes = 0;
bool submit_ok = true;
uint64_t submitted_dst = 0, submitted_src = 0;
struct AsyncCtx { int32_t* completion_error_code{}; int64_t* args{}; };
AsyncCtx get_async_ctx(int64_t* args) { return {nullptr, args}; }
void pipe_barrier(int) {}
struct Workspace { uint64_t addr = 1; };
struct CommContext {
  uint32_t rankNum = 2, rankId = 0;
  uint64_t windowsIn[2] = {0x10000, 0x20000};
  uint64_t winSize = 256;
  Workspace workspace;
};
enum class CommWorkspaceKind { URMA };
template <CommWorkspaceKind> Workspace& comm_workspace(CommContext& c) { return c.workspace; }
namespace pto2 {
namespace detail {
void defer_error(AsyncCtx&, int32_t) { ++errors; }
void defer_flush(AsyncCtx&) { ++flushes; }
}
}
namespace simpler::urma {
template <typename T> T* peer_mr_ptr(uint8_t*, uint32_t peer, uint64_t off) {
  assert(peer == 1);
  return reinterpret_cast<T*>(0x20000 + off);
}
}
namespace pto {
enum class TileType { Vec };
enum class BLayout { RowMajor };
template <TileType, typename T, int, int, BLayout, int, int> struct Tile {};
constexpr int DYNAMIC = -1;
template <int...> struct Shape {
  int64_t elements;
  Shape(int, int, int, int, int64_t n) : elements(n) {}
};
template <int...> struct Stride { template <typename... A> Stride(A...) {} };
template <typename T, typename S, typename R> struct GlobalTensor {
  T* ptr;
  int64_t bytes;
  GlobalTensor(T* p, S shape, R) : ptr(p), bytes(shape.elements * sizeof(T)) {}
};
}
namespace simpler::urma { bool valid_domain_workspace(const Workspace&) { return true; } }
namespace pto::comm {
enum class DmaEngine { URMA };
enum class AsyncSubmitMode { IMMEDIATE, DEFER, DEFER_AND_SUBMIT };
namespace urma { enum class UrmaCqePolicy { NoCqe = 0, OneCqe = 1, Final = 2 }; }
struct AsyncSession;
struct AsyncEvent {
  bool postFailed = false;
  static AsyncEvent Failed(DmaEngine) { return {true}; }
};
struct AsyncSession {
  bool valid = true;
  struct {
    struct {
      uint32_t qpCount = 1;
      urma::UrmaCqePolicy cqePolicy = urma::UrmaCqePolicy::OneCqe;
    } urma;
  } cfg;
  AsyncSubmitMode submitMode{};
  uint32_t batchSize = UINT32_MAX;
  uint32_t qpIdxBase = 0;
  uint8_t* contextGm = nullptr;
};
bool expect_put = true;
bool fail_post = false;
int native_posts = 0;
const AsyncSession* posting_session = nullptr;
inline urma::UrmaCqePolicy expected_policy = urma::UrmaCqePolicy::OneCqe;
inline AsyncSubmitMode expected_mode = AsyncSubmitMode::IMMEDIATE;
inline uint32_t expected_batch = UINT32_MAX;
template <DmaEngine Engine, typename T>
AsyncEvent record_post(T& dst, T& src, const AsyncSession& session, uint32_t peer, bool put) {
  static_assert(Engine == DmaEngine::URMA);
  assert(session.cfg.urma.cqePolicy == expected_policy);
  assert(session.submitMode == expected_mode && session.batchSize == expected_batch);
  assert(put == expect_put && peer == 1);
  assert(dst.bytes == 32 && src.bytes == 32);
  ++native_posts;
  posting_session = &session;
  submitted_dst = reinterpret_cast<uint64_t>(dst.ptr);
  submitted_src = reinterpret_cast<uint64_t>(src.ptr);
  return {fail_post};
}
template <DmaEngine Engine, typename T>
AsyncEvent TPUT_ASYNC(T& dst, T& src, const AsyncSession& session, uint32_t peer) {
  return record_post<Engine>(dst, src, session, peer, true);
}
template <DmaEngine Engine, typename T>
AsyncEvent TGET_ASYNC(T& dst, T& src, const AsyncSession& session, uint32_t peer) {
  return record_post<Engine>(dst, src, session, peer, false);
}
}
namespace simpler::urma {
// Simulate an external poller that can fail independently of a successful post.
bool poll_ok = true;
int64_t* expected_args = nullptr;
bool wait_native_event(
    AsyncCtx& ctx, const pto::comm::AsyncSession& session, const pto::comm::AsyncEvent& event) {
  assert(ctx.args == expected_args);
  assert(&session == pto::comm::posting_session);
  return !event.postFailed && poll_ok;
}
}
struct Request { uint64_t dst, src; };
template <typename T> Request UrmaTput(T dst, T src, uint8_t*, uint32_t) {
  assert(dst.bytes == 32 && src.bytes == 32);
  return {reinterpret_cast<uint64_t>(dst.ptr), reinterpret_cast<uint64_t>(src.ptr)};
}
template <typename T> Request UrmaTget(T dst, T src, uint8_t* w, uint32_t p) {
  return UrmaTput(dst, src, w, p);
}
bool send_request_entry(AsyncCtx&, Request request) {
  ++submissions;
  submitted_dst = request.dst;
  submitted_src = request.src;
  return submit_ok;
}
bool send_request_entry(AsyncCtx& ctx, Request request, pto::comm::AsyncSession&) {
  return send_request_entry(ctx, request);
}
"""
    cases = r"""
int main() {
  CommContext comm;
  int64_t raw_args = 0;
  simpler::urma::expected_args = &raw_args;
  auto* ctx = reinterpret_cast<int64_t*>(&comm);
  auto* remote = reinterpret_cast<float*>(0x10040);
  // Cover local pointers both below and above the remote domain's window.
  for (uint64_t address : {uint64_t{0x8000}, uint64_t{0x30000}}) {
    auto* local = reinterpret_cast<float*>(address);
    errors = submissions = flushes = 0;
    const int64_t span = checks ? 64 : 0;
    submit_ok = true;
    pypto_urma_put_async_f32(&raw_args, ctx, remote, local, 4, 8, 32, 1, span, span);
    assert(errors == 0 && submissions == 1);
    assert(submitted_dst == 0x20044 && submitted_src == address + 8);
    pypto_urma_get_async_f32(&raw_args, ctx, local, remote, 8, 4, 32, 1, span, span);
    assert(errors == 0 && submissions == 2);
    assert(submitted_dst == address + 8 && submitted_src == 0x20044);
    assert(flushes == 0);
    // Simpler owns the error code on submission failure. Publish it once.
    submit_ok = false;
    pypto_urma_put_async_f32(&raw_args, ctx, remote, local, 4, 8, 32, 1, span, span);
    pypto_urma_get_async_f32(&raw_args, ctx, local, remote, 8, 4, 32, 1, span, span);
    assert(errors == 0 && submissions == 4 && flushes == 2);
    submit_ok = true;
    auto* outside = reinterpret_cast<float*>(0x10100);
    if (checks) {
      // Local view bounds remain enforced in each direction.
      pypto_urma_put_async_f32(&raw_args, ctx, remote, local, 0, 40, 32, 1, span, span);
      pypto_urma_get_async_f32(&raw_args, ctx, local, remote, 40, 0, 32, 1, span, span);
      assert(errors == 2 && submissions == 4);
      // Remote view bounds and the selected communication window remain enforced.
      pypto_urma_put_async_f32(&raw_args, ctx, remote, local, 40, 0, 32, 1, span, span);
      pypto_urma_get_async_f32(&raw_args, ctx, local, outside, 0, 0, 32, 1, span, span);
      assert(errors == 4 && submissions == 4);
      // Check rank before narrowing, and base + byte offset before forming pointers.
      pypto_urma_put_async_f32(&raw_args, ctx, remote, local, 0, 0, 32, (1LL << 32) + 1, span, span);
      pypto_urma_get_async_f32(&raw_args, ctx, local, remote, 0, 0, 32, 0, span, span);
      auto* high = reinterpret_cast<float*>(UINT64_MAX - 3);
      pypto_urma_get_async_f32(&raw_args, ctx, high, remote, 8, 0, 32, 1, span, span);
      pypto_urma_put_async_f32(&raw_args, ctx, remote, local, 0, 0, 0, 1, span, span);
      pypto_urma_get_async_f32(&raw_args, ctx, local, remote, 0, 0, 3, 1, span, span);
      comm.workspace.addr = 0;
      pypto_urma_put_async_f32(&raw_args, ctx, remote, local, 0, 0, 32, 1, span, span);
      assert(errors == 10 && flushes == 12 && submissions == 4);
      comm.workspace.addr = 1;
    }
    // Exercise the event path independently of the tensor check mode.
    errors = submissions = 0;
    pto::comm::AsyncSession session;
    pypto_urma_submit<true, false>(&raw_args, ctx, session, remote, local, 32, 1);
    assert(errors == 0 && submissions == 1 && submitted_dst == 0x20040 && submitted_src == address);
    pypto_urma_submit<true, false>(&raw_args, ctx, session, outside, local, 32, 1);
    comm.winSize = 1ULL << 34;
    pypto_urma_submit<true, false>(
        &raw_args, ctx, session, remote, local, (1LL << 32) + 32, 1);
    comm.winSize = 256;
    assert(errors == 2 && submissions == 1);

    // Each freshly built session starts with the ISA defaults.
    pto::comm::expected_policy = pto::comm::urma::UrmaCqePolicy::OneCqe;
    pto::comm::expected_mode = pto::comm::AsyncSubmitMode::IMMEDIATE;
    pto::comm::expected_batch = UINT32_MAX;
    pto::comm::native_posts = 0;
    pto::comm::fail_post = false;
    auto put = [&](float* dst) {
      return pypto_urma_submit<true, true>(
          &raw_args, ctx, session, dst, local, 32, 1);
    };
    assert(pypto_urma_wait_event(&raw_args, put(remote + 1), session));
    assert(submitted_dst == 0x20044 && submitted_src == address);
    assert(errors == 2 && submissions == 1 && pto::comm::native_posts == 1);
    assert(!pypto_urma_wait_event(&raw_args, put(outside), session));
    assert(errors == 3 && pto::comm::native_posts == 1);
    pto::comm::fail_post = true;
    assert(!pypto_urma_wait_event(&raw_args, put(remote), session));
    assert(errors == 4 && submissions == 1 && pto::comm::native_posts == 2);

    // Setters leave the queue untouched. Posts and waits retain the live policy.
    pto::comm::fail_post = false;
    pto::comm::expected_policy = pto::comm::urma::UrmaCqePolicy::NoCqe;
    pto::comm::expected_mode = pto::comm::AsyncSubmitMode::DEFER;
    pto::comm::expected_batch = 4;
    pypto_urma_set_session_config(session, 0, 1, 4);
    assert(pto::comm::native_posts == 2 && submissions == 1);
    (void)put(remote + 1);
    assert(errors == 4 && pto::comm::native_posts == 3);
    pto::comm::expected_policy = pto::comm::urma::UrmaCqePolicy::Final;
    pto::comm::expected_mode = pto::comm::AsyncSubmitMode::DEFER_AND_SUBMIT;
    pto::comm::expected_batch = 2;
    pypto_urma_set_session_config(session, 2, 2, 2);
    // Close the PUT prefix with a GET using the same queue and a new policy.
    assert(pto::comm::posting_session == &session);
    pto::comm::expect_put = false;
    auto done = pypto_urma_submit<false, true>(&raw_args, ctx, session, local, remote + 1, 32, 1);
    assert(pypto_urma_wait_event(&raw_args, done, session));
    assert(submitted_dst == address && submitted_src == 0x20044);
    pto::comm::expect_put = true;
    assert(errors == 4 && pto::comm::native_posts == 4);
    assert(session.cfg.urma.cqePolicy == pto::comm::expected_policy);
    assert(session.submitMode == pto::comm::expected_mode && session.batchSize == 2);
    pypto_urma_set_session_config(session, 1, 0, UINT32_MAX);
    pto::comm::expected_policy = pto::comm::urma::UrmaCqePolicy::OneCqe;
    pto::comm::expected_mode = pto::comm::AsyncSubmitMode::IMMEDIATE;
    pto::comm::expected_batch = UINT32_MAX;
    assert(pypto_urma_wait_event(&raw_args, put(remote + 1), session));
    assert(errors == 4 && pto::comm::native_posts == 5);

    simpler::urma::poll_ok = false;
    assert(!pypto_urma_wait_event(&raw_args, put(remote), session));
    assert(pto::comm::native_posts == 6 && submissions == 1);
    simpler::urma::poll_ok = true;

    // Both policies exist before either post. Switch back to the first logical
    // handle after a covering wait, then reset only the second handle.
    PyptoUrmaPolicy prefix{}, final{}, untouched{};
    pypto_urma_set_view_config(prefix, 0, 1, 8);
    pypto_urma_set_view_config(final, 2, 2, 2);
    for (int i = 0; i < 2; ++i) {
      pypto_urma_select_policy(session, prefix);
      pto::comm::expected_policy = pto::comm::urma::UrmaCqePolicy::NoCqe;
      pto::comm::expected_mode = pto::comm::AsyncSubmitMode::DEFER;
      pto::comm::expected_batch = 8;
      (void)put(remote + 1);
      pypto_urma_select_policy(session, final);
      pto::comm::expected_policy = pto::comm::urma::UrmaCqePolicy::Final;
      pto::comm::expected_mode = pto::comm::AsyncSubmitMode::DEFER_AND_SUBMIT;
      pto::comm::expected_batch = 2;
      assert(pypto_urma_wait_event(&raw_args, put(remote + 1), session));
    }
    pypto_urma_set_view_config(final, 1, 0, UINT32_MAX);
    pypto_urma_select_policy(session, untouched);
    assert(session.cfg.urma.cqePolicy == pto::comm::urma::UrmaCqePolicy::OneCqe);
    assert(session.submitMode == pto::comm::AsyncSubmitMode::IMMEDIATE);
    assert(session.batchSize == UINT32_MAX);
    pypto_urma_select_policy(session, prefix);
    assert(session.cfg.urma.cqePolicy == pto::comm::urma::UrmaCqePolicy::NoCqe);
    assert(session.submitMode == pto::comm::AsyncSubmitMode::DEFER && session.batchSize == 8);
    assert(pto::comm::native_posts == 10 && pto::comm::posting_session == &session);
    pypto_urma_set_session_config(session, 1, 0, UINT32_MAX);
    pypto_urma_submit<false, false>(&raw_args, ctx, session, local, remote, 32, 1);
    assert(submissions == 2 && submitted_dst == address && submitted_src == 0x20040);
  }
}
"""
    source = tmp_path / "adapter_guards.cpp"
    source.write_text(
        "#include <initializer_list>\n"
        + preamble
        + (_URMA_ERROR_HELPER if not checks else "")
        + _generate_urma_transfer_adapter(transfer_func, urma_debug_checks=checks)
        + _URMA_SESSION_ADAPTER
        + _URMA_EVENT_ADAPTER.replace("__PYPTO_WQE_BYTES__", "2048")
        + f"constexpr bool checks = {str(checks).lower()};"
        + cases
    )
    binary = tmp_path / "adapter_guards"
    subprocess.run([compiler, "-std=c++17", str(source), "-o", str(binary)], check=True, capture_output=True)
    subprocess.run([str(binary)], check=True)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
