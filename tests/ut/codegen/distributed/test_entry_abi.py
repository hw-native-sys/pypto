# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Distributed entry ABI persistence and execution of generated HOST dispatch."""

import json
import py_compile
from types import SimpleNamespace
from unittest.mock import MagicMock
from unittest.mock import call as mock_call

import pypto.language as pl
import pypto.language.distributed as pld
import pytest
from pypto import DataType, InternalError, ir
from pypto.ir.param_info import _extract_func_param_infos
from pypto.pypto_core import codegen, passes
from pypto.runtime import DomainBufferSpec
from pypto.runtime.comm_domain import CommDomain, DomainState, build_domain_layout
from pypto.runtime.distributed_args import (
    decode_domain_ref,
    encode_domain_ref,
    pack_entry_args,
)

# This HOST dimension must not overwrite the first external window's generated rank map.
rows = pl.dynamic("__domain_0_ranks")


@pl.program
class Program:
    @pl.function(level=pl.Level.CHIP, role=pl.Role.Orchestrator)
    def chip(
        self,
        a: pld.DistributedTensor[[65], pl.UINT8],
        n: pl.Scalar[pl.INT32],
        b: pld.DistributedTensor[[65], pl.UINT8],
    ):
        return

    @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
    def host(
        self,
        a: pld.DistributedTensor[[65], pl.UINT8],
        n: pl.Scalar[pl.INT32],
        b: pld.DistributedTensor[[65], pl.UINT8],
        x: pl.Tensor[[rows], pl.FP32],
    ):
        self.chip(a, n, b, device=2)


def plan():
    program = passes.materialize_dist_tensor_ctx()(Program)
    name = program.get_global_var("host")
    assert name is not None
    host = program.functions[name]
    params, _, _ = _extract_func_param_infos(host, host_entry=True)
    return program, params


@pytest.mark.parametrize("dim_name", ["domain_prefix", "domain_prefix_", "persistent"])
def test_domain_prefix_survives_host_bindings(dim_name):
    """Neither recovered dimensions nor raw scalar names may replace the domain namespace."""
    pytest.importorskip("simpler.task_interface")
    dim = pl.dynamic(dim_name)

    @pl.program
    class Prefix:
        @pl.function(type=pl.FunctionType.Orchestration)
        def chip(self, data: pld.DistributedTensor[[1], pl.INT32]):
            return

        @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
        def host(self, x: pl.Tensor[[dim], pl.FP32], domain_prefix: pl.Scalar[pl.INT32]):
            buf = pld.alloc_window_buffer(pl.INT32.get_byte())
            data = pld.window(buf, [1], dtype=pl.INT32)
            for r in pl.range(pld.world_size()):
                self.chip(data, device=r)

    program = passes.materialize_comm_domain_scopes()(Prefix)
    module = {}
    exec(codegen.DistributedCodegen().generate(passes.materialize_dist_tensor_ctx()(program)), module)
    orch = MagicMock()
    # Exercise acquisition without submitting any CHIP work.
    for persistent in (False, True):
        module["host"](
            orch,
            MagicMock(
                tensor=MagicMock(side_effect=[SimpleNamespace(shapes=(8,))]),
                scalar=MagicMock(side_effect=[3]),
            ),
            None,
            tensors={},
            callables={},
            sub_ids={},
            _keep=[],
            world_size=0,
            domain_prefix="decode:",
            persistent=persistent,
        )
        options = orch.get_or_allocate_domain.call_args.kwargs
        assert options["name"] == "decode:comm_d0"
        assert options["retain_after_run"] is persistent


@pytest.mark.parametrize("persistent", [False, True])
def test_rdma_config_reaches_generated_domain_acquisition(persistent):
    """A prepared worker passes resources without taking ownership of Simpler's domain lifetime."""
    pytest.importorskip("simpler.task_interface")
    from pypto.runtime.distributed_runner import _make_dispatch_orchestration  # noqa: PLC0415
    from simpler.workspace_config import RdmaConfig  # noqa: PLC0415

    @pl.program
    class Transfer:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(
            self, dst: pld.DistributedTensor[[16], pl.FP32], src: pld.DistributedTensor[[16], pl.FP32]
        ):
            scratch = pl.tile.create([1, 512], pl.UINT8, target_memory=pl.Mem.Vec)
            session = pld.system.make_session(pld.get_comm_ctx(src), scratch, engine=pld.CommEngine.RDMA)
            out, event = pld.tensor.get_async_event(dst, 1, src, session)
            pld.system.defer_wait_event(event, session)

        @pl.function(type=pl.FunctionType.Orchestration)
        def chip(self, dst: pld.DistributedTensor[[16], pl.FP32], src: pld.DistributedTensor[[16], pl.FP32]):
            self.kernel(dst, src)

        @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
        def host(self):
            a = pld.alloc_window_buffer(64)
            b = pld.alloc_window_buffer(64)
            dst = pld.window(a, [16], dtype=pl.FP32)
            src = pld.window(b, [16], dtype=pl.FP32)
            for r in pl.range(pld.world_size()):
                self.chip(dst, src, device=r)

    program = passes.materialize_comm_domain_scopes()(Transfer)
    module = {}
    exec(codegen.DistributedCodegen().generate(passes.materialize_dist_tensor_ctx()(program)), module)
    for config in (None, RdmaConfig(qp_num=2)):
        orch = MagicMock()
        # A zero world size exercises domain acquisition without launching CHIP work.
        dispatch = _make_dispatch_orchestration(
            module["host"],
            {},
            {},
            {},
            None,
            0,
            [],
            persistent=persistent,
            domain_prefix="decode:",
            rdma_config=config,
        )
        dispatch(orch, None, None)
        orch.get_or_allocate_domain.assert_called_once()
        options = orch.get_or_allocate_domain.call_args.kwargs
        assert options["name"] == "decode:comm_d0"
        assert options["retain_after_run"] is persistent
        assert options["workspace_engines"] == (("rdma",) if config is None else {"rdma": config})
        orch.allocate_domain.assert_not_called()


def test_public_parameter_metadata_follows_source_order():
    program, params = plan()
    host = codegen.DistributedCodegen().generate(program)
    assert "__index_0 = _args.scalar(0)" in host
    assert "__index_2 = _args.scalar(2)" in host
    assert "_resolve_domain(orch, __run_domains, _args.scalar(3), _args.scalar(4), _args.scalar(5))" in host
    assert "_resolve_domain(orch, __run_domains, _args.scalar(6), _args.scalar(7), _args.scalar(8))" in host
    assert "__slot_2 = __domain_2.buffers[__index_2].name" in host
    assert "_entry_bindings" not in host
    assert [(p.name, p.is_distributed) for p in params] == [
        ("a", True),
        ("n", False),
        ("b", True),
        ("x", False),
    ]


def test_codegen_requires_materialized_context_suffix():
    # A direct codegen call bypasses the pass that appends the HOST window contexts.
    with pytest.raises(InternalError, match="Expected one input CommCtx suffix per DistributedTensor"):
        codegen.DistributedCodegen().generate(Program)


def test_window_imports_are_local_to_the_generated_module():
    @pl.program
    class Plain:
        @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
        def host(self):
            return

    generator = codegen.DistributedCodegen()
    program, _ = plan()
    source = generator.generate(program)
    preamble, _, body = source.partition("def host(")
    assert "import builtins" in preamble and "CommDomainRef" in preamble
    assert preamble.count("_DTYPE_UINT8 = DataType.UINT8") == 1
    assert body.count("dtype=_DTYPE_UINT8") == 2
    assert body and "import " not in body
    plain = generator.generate(Plain)
    assert "CommDomainRef" not in plain and "import builtins" not in plain
    assert "_resolve_domain" not in plain and "DataType" not in plain


def test_codegen_rejects_context_before_materialized_suffix():
    @pl.program
    class ExtraContext:
        @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
        def host(self, extra: pld.CommCtx, window: pld.DistributedTensor[[4], pl.FP32], ctx: pld.CommCtx):
            return

    with pytest.raises(InternalError, match="CommCtx must form the entry suffix"):
        codegen.DistributedCodegen().generate(ExtraContext)


@pytest.fixture
def host_wire():
    buffer = pytest.importorskip("simpler.buffer")
    from simpler.task_interface import DataType as WireType  # noqa: PLC0415

    store = buffer.create_host_shared_buffer(
        16, buffer.mint_owner_instance_id(), 1, access=buffer.AccessMode.READ
    )
    try:
        yield store.tensor(shapes=(4,), dtype=WireType.FLOAT32)
    finally:
        store.close()


def test_entry_unpacks_each_slot_once_before_repeated_dispatch(host_wire):
    @pl.program
    class Mixed:
        @pl.function(level=pl.Level.CHIP, role=pl.Role.Orchestrator)
        def chip(self, x: pl.Tensor[[4], pl.FP32], n: pl.Scalar[pl.INT32], scale: pl.Scalar[pl.FP32]):
            return

        @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
        def host(self, orch: pl.Tensor[[4], pl.FP32], n: pl.Scalar[pl.INT32], scale: pl.Scalar[pl.FP32]):
            for i in pl.range(3):
                self.chip(orch, n, scale, worker=i)

    params, _, _ = _extract_func_param_infos(Mixed.get_function("host"), host_entry=True)
    packed, _ = pack_entry_args(params, [host_wire, -7, 1.25])
    entry_args = MagicMock(wraps=packed)
    module = {}
    source = codegen.DistributedCodegen().generate(Mixed)
    exec(source, module)
    module["TaskArgs"] = MagicMock
    orch = MagicMock()
    module["host"](
        orch, entry_args, None, tensors={}, callables={"chip": 1}, sub_ids={}, _keep=[], world_size=3
    )
    entry_args.tensor.assert_called_once_with(0)
    assert entry_args.scalar.call_args_list == [mock_call(0), mock_call(1)]
    assert orch.submit_next_level.call_count == 3
    for invocation in orch.submit_next_level.call_args_list:
        child = invocation.args[1]
        assert child.add_scalar.call_args_list == [mock_call(-7), mock_call(1.25)]
        assert child.add_tensor.call_args.args[0].shapes == (4,)


@pytest.mark.parametrize("borrowed", [False, True])
@pytest.mark.parametrize("second_ref", [(b"instance", 2, 1), (b"instance", 1, 2), (b"another!", 1, 1)])
def test_actual_dispatch_values_follow_runtime_slots(borrowed, second_ref, host_wire):
    CommDomainRef = pytest.importorskip("simpler.comm_domain").CommDomainRef

    program, params = plan()
    module = {}
    exec(codegen.DistributedCodegen().generate(program), module)
    module["CommDomainRef"] = MagicMock(wraps=CommDomainRef)
    worker = MagicMock(_external_domains={}, dc=SimpleNamespace(device_ids=[4, 2, 5]))
    orch = MagicMock()
    domains = []
    # Each field, including generation, must distinguish two domains in the same invocation.
    for id_, ref_fields in enumerate(((b"instance", 1, 1), second_ref), 1):
        specs = [DomainBufferSpec(k, (65,), DataType.UINT8) for k in ("p", "q")]
        owner = CommDomain(worker, (2, 0), build_domain_layout(specs)[0], "device", ())
        owner._ref = CommDomainRef(*ref_fields)
        owner._state = DomainState.LIVE
        worker._external_domains[owner.ref] = owner
        native = MagicMock()
        native.workers.__iter__.return_value = () if borrowed else (2, 0)
        native.contexts = {2: SimpleNamespace(domain_rank=3)} if borrowed else {}
        native.buffers = [SimpleNamespace(name=k, count=65, nbytes=128) for k in ("p", "q")]
        native.member.return_value.buffers = {k: MagicMock() for k in ("p", "q")}
        for k in ("p", "q"):
            native.member.return_value.buffers[k].tensor.return_value = f"{id_}/{k}"
        domains.append((owner, native))
    orch.get_domain.side_effect = dict((o.ref, n) for o, n in domains).__getitem__
    module["TaskArgs"] = MagicMock
    submit = orch.submit_next_level
    (d, _), (e, _) = domains
    # Each formal keeps its own window and context, even when both refer to the same buffer.
    for a, b, expected in [
        (d.tensor("q"), d.tensor("p"), ["1/q", "1/p", -7]),
        (e.tensor("p"), d.tensor("q"), ["2/p", "1/q", -7]),
        (e.tensor("p"), e.tensor("p"), ["2/p", "2/p", -7]),
    ]:
        entry_args, owners = pack_entry_args(
            params, [a, -7, b, host_wire], worker, module["_PYPTO_WINDOW_REQUIREMENTS"]
        )
        assert tuple(owner.ref for owner in owners) == tuple(dict.fromkeys((a.domain_ref, b.domain_ref)))
        scalars = tuple(entry_args.scalar(i) for i in range(entry_args.scalar_count()))
        assert scalars == (
            a.buffer_index,
            2**32 - 7,
            b.buffer_index,
            *encode_domain_ref(a.domain_ref),
            *encode_domain_ref(b.domain_ref),
        )
        assert entry_args.tensor_count() == 1
        assert entry_args.tensor(0).shapes == (4,)
        orch.get_domain.reset_mock()
        module["CommDomainRef"].reset_mock()
        for _, native in domains:
            native.workers.reset_mock()
        module["host"](
            orch,
            entry_args,
            None,
            tensors={},
            callables={"chip": 1},
            sub_ids={},
            _keep=[],
            world_size=3,
        )
        # Even on a repeated call the new Run must register each distinct domain once.
        refs = {a.domain_ref, b.domain_ref}
        assert module["CommDomainRef"].call_count == orch.get_domain.call_count == len(refs)
        for owner, native in domains:
            assert native.workers.__iter__.call_count == int(owner.ref in refs)
        calls = submit.call_args.args[1].mock_calls
        # Logical worker 2 is local rank 0 for the owner, global rank 3 on a grant.
        rank = 3 if borrowed else 0
        assert [call.args[0] for call in calls[:-2]] == expected
        for call, tensor in zip(calls[-2:], (a, b), strict=True):
            native = dict((o.ref, n) for o, n in domains)[tensor.domain_ref]
            native.member.assert_called_with(rank)
            assert call[0] == "add_domain_context" and call.args == (native, rank)
        submit.reset_mock()
        for pos in (0, 2):
            invalid_args = type(entry_args)()
            invalid_args.add_tensor(host_wire)
            for i, value in enumerate(scalars):
                invalid_args.add_scalar(2 if i == pos else value)  # Both domains have two buffers.
            with pytest.raises(IndexError):
                module["host"](
                    orch,
                    invalid_args,
                    None,
                    tensors={},
                    callables={"chip": 1},
                    sub_ids={},
                    _keep=[],
                    world_size=3,
                )
        submit.assert_not_called()
    reqs = module["_PYPTO_WINDOW_REQUIREMENTS"]
    args = [d.tensor("p"), 7, e.tensor("q"), host_wire]
    with pytest.raises(ValueError, match="different worker"):
        pack_entry_args(params, args, MagicMock(_external_domains={}, dc=worker.dc), reqs)
    with pytest.raises(ValueError, match="target worker 1"):
        pack_entry_args(params, args, worker, {**reqs, 0: (True, (), None)})
    with pytest.raises(ValueError, match="requires urma"):
        pack_entry_args(params, args, worker, {**reqs, 2: (False, (2,), "urma")})
    with pytest.raises(TypeError, match="requires DomainTensor"):
        pack_entry_args(params, [object(), *args[1:]], worker, reqs)
    ref = CommDomainRef(b"\xff" * 8, 2**64 - 1, 2**63)
    encoded = encode_domain_ref(ref)
    from simpler.task_interface import TaskArgs  # noqa: PLC0415

    args = TaskArgs()
    for value in encoded:
        args.add_scalar(value)
    assert decode_domain_ref(args, 0) == ref


@pl.jit.incore
def copy_window(
    src: pld.DistributedTensor[[2, 32], pl.UINT8], dst: pl.Out[pl.Tensor[[2, 32], pl.UINT8]]
) -> pl.Tensor[[2, 32], pl.UINT8]:
    return pl.store(pl.load(src, [0, 0], [2, 32]), [0, 0], dst)


@pl.jit
def read_window_chip(
    src: pld.DistributedTensor[[2, 32], pl.UINT8], dst: pl.Out[pl.Tensor[[2, 32], pl.UINT8]]
) -> pl.Tensor[[2, 32], pl.UINT8]:
    return copy_window(src, dst)


@pl.jit.host
def read_window(
    src: pld.DistributedTensor[[2, 32], pl.UINT8, pl.MemRef("src", 0, 64)],
    dst: pl.Out[pl.Tensor[[2, 32], pl.UINT8]],
) -> pl.Tensor[[2, 32], pl.UINT8]:
    return read_window_chip(src, dst, device=0)


def test_host_slice_rejects_external_window(tmp_path):
    from pypto.runtime import RunConfig  # noqa: PLC0415

    @pl.jit.host
    def slice_host(
        src: pld.DistributedTensor[[4, 32], pl.UINT8], dst: pl.Out[pl.Tensor[[2, 32], pl.UINT8]]
    ) -> pl.Tensor[[2, 32], pl.UINT8]:
        return read_window_chip(pl.slice(src, [2, 32], [1, 0]), dst, device=0)

    with pytest.raises(ValueError, match="tensor.slice.*supports plain Tensor operands only"):
        slice_host.compile(config=RunConfig(save_kernels_dir=str(tmp_path)))


def test_external_window_cold_load(tmp_path):
    from pypto.runtime import RunConfig  # noqa: PLC0415

    compiled = read_window.compile(config=RunConfig(save_kernels_dir=str(tmp_path)))
    metadata = tmp_path / "distributed_meta.json"
    raw = json.loads(metadata.read_text())
    assert raw["schema"] == 13
    assert [p.get("is_distributed", False) for p in raw["params"]] == [True, False]
    assert "l3_entry" not in raw
    assert type(compiled).from_dir(tmp_path)._get_metadata()[0] == compiled._get_metadata()[0]
    raw["params"][0]["shape"][0] += 1
    metadata.write_text(json.dumps(raw))
    with pytest.raises(ValueError, match="parameter metadata"):
        type(compiled).from_dir(tmp_path)
    raw["schema"] = 4
    metadata.write_text(json.dumps(raw))
    with pytest.raises(ValueError, match="Incompatible .* schema 4 .*recompile"):
        type(compiled).from_dir(tmp_path)


def test_recompile_external_window_retires_previous_chip_binaries(tmp_path):
    from pypto.ir.distributed_compiled_program import DistributedCompiledProgram  # noqa: PLC0415
    from pypto.runtime._binary_cache import binary_context_path  # noqa: PLC0415
    from pypto.runtime._prebuilt import BINARY_MANIFEST  # noqa: PLC0415
    from pypto.runtime.distributed_runner import _assemble_chip_callables  # noqa: PLC0415

    # An earlier prebuild and an ordinary dispatch both left reusable binaries.
    chip = tmp_path / "next_levels" / "read_window_chip"
    stamp = binary_context_path(chip)
    stamp.parent.mkdir(parents=True)
    stamp.write_text("{}")
    config = chip / "kernel_config.py"
    config.write_text("KERNELS = []")
    bytecode = chip / "__pycache__" / "kernel_config.previous.pyc"
    py_compile.compile(str(config), cfile=str(bytecode), doraise=True)
    marker = tmp_path / BINARY_MANIFEST
    marker.write_text('{"schema":2,"platform":"a5","chips":["read_window_chip"]}')

    # A source-only build emits new PTO but no executable CHIP configuration.
    ir.compile(read_window.specialize(), output_dir=str(tmp_path), skip_ptoas=True)
    with pytest.raises(RuntimeError, match="No chip-level tasks"):
        _assemble_chip_callables(DistributedCompiledProgram.from_dir(tmp_path))
    assert not marker.exists()
    assert not stamp.exists()
    assert not bytecode.exists()


def test_external_parameter_and_local_scratch_have_separate_bindings():
    @pl.program
    class Mixed:
        @pl.function(level=pl.Level.CHIP, role=pl.Role.Orchestrator)
        def chip(
            self,
            table: pld.DistributedTensor[[64], pl.UINT8],
            scratch: pl.InOut[pld.DistributedTensor[[64], pl.UINT8]],
        ):
            return

        @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
        def host(self, table: pld.DistributedTensor[[64], pl.UINT8]):
            storage = pld.alloc_window_buffer(64)
            scratch = pld.window(storage, [64], dtype=pl.UINT8)
            self.chip(table, scratch, device=0)

    program = passes.materialize_comm_domain_scopes()(Mixed)
    program = passes.materialize_dist_tensor_ctx()(program)
    generated = codegen.DistributedCodegen().generate(program)
    assert generated.count(".add_tensor(") == 2
    assert generated.count(".add_domain_context(") == 2
    assert generated.count("orch.get_or_allocate_domain(") == 1
    assert 'CommBufferSpec(name="storage"' in generated
    assert "__domain_0.member(__domain_0_ranks[0]).buffers[__slot_0].tensor(" in generated
    assert '__comm_d0.member(__comm_d0_ranks[0]).buffers["storage"].tensor(' in generated

    from pypto.runtime.distributed_runner import _make_dispatch_orchestration  # noqa: PLC0415

    domain_ref = pytest.importorskip("simpler.comm_domain").CommDomainRef(b"external", 3, 1)
    module = {}
    exec(generated, module)
    module["TaskArgs"] = MagicMock
    orch = MagicMock()
    external = orch.get_domain.return_value
    external.workers = (0,)
    external.buffers = [SimpleNamespace(name="table", count=64, nbytes=64)]
    scratch = orch.get_or_allocate_domain.return_value
    scratch.workers = (0,)
    entry_args = MagicMock()
    entry_args.scalar.side_effect = (0, *encode_domain_ref(domain_ref)).__getitem__
    bound = _make_dispatch_orchestration(
        module["host"], {}, {"chip": 1}, {}, None, 1, [], persistent=True, domain_prefix="p:"
    )
    bound(orch, entry_args, None)
    orch.get_domain.assert_called_once_with(domain_ref)
    assert orch.get_or_allocate_domain.call_args.kwargs["name"] == "p:comm_d0"
    orch.submit_next_level.assert_called_once()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
