# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Prepare real full-network inputs on CPU, then execute precompiled PROGRAM entries."""

import argparse
import importlib
import json
import mmap
import os
import sys
import time
from pathlib import Path

import torch
from safetensors import safe_open

CACHES = {
    "kv_cache",
    "hca_cmp_kv",
    "csa_cmp_kv",
    "idx_kv_cache",
    "idx_kv_scale",
    "hca_compress_state",
    "csa_compress_state",
    "csa_inner_compress_state",
}
BLOCKS = dict(
    ori_block_num=16,
    cmp_block_num=8,
    idx_block_num=8,
    hca_state_block_num=32,
    csa_state_block_num=64,
    inner_state_block_num=64,
)


def weight_store_class():
    """Resolve the optional CPU preparation dependency with setup guidance."""
    try:
        from pypto_serving.model.deepseek.weight_loader import (  # noqa: PLC0415
            DeepSeekV4WeightStore,
        )
    except ModuleNotFoundError as exc:
        if exc.name != "pypto_serving":
            raise
        raise RuntimeError(
            "DeepSeek CPU preparation requires pypto-serving. Install the compatible "
            "revision or add its checkout to PYTHONPATH; see the DeepSeek full-network "
            "validation section in docs/en/dev/runtime/kernel-mode.md for the version, "
            "sidecar generation, and preparation commands."
        ) from exc

    return DeepSeekV4WeightStore


def prepare(args):
    """Never invoke a fixture's random weight initializer."""
    DeepSeekV4WeightStore = weight_store_class()

    sys.path[:0] = [str(args.model_source), str(args.model_source.parents[1])]
    sys.argv = [sys.argv[0], "--ep", "8", "--tp", "8", "--num-layers", "43", "--moe-shape", args.phase]
    config = importlib.import_module("config")
    if args.phase == "decode":
        config.DECODE_BATCH, config.DECODE_SEQ, config.DECODE_TOKENS = 8, 1, 8
        config.MOE_TOKENS, config.DECODE_RECV_MAX, config.RECV_MAX = 8, 64, 64
    module = importlib.import_module(args.phase + "_fwd")
    utils = importlib.import_module("utils")
    weight_map = json.loads((args.model / "model.safetensors.index.json").read_text())["weight_map"]
    model_config = json.loads((args.model / "config.json").read_text())
    weight_store = DeepSeekV4WeightStore(model_dir=str(args.model), weight_map=weight_map)
    fingerprint = weight_store.packed_stacked_layer_weights_fingerprint(
        ranks=8,
        n_routed_experts=256,
        compress_ratios=model_config["compress_ratios"][:43],
        num_hash_layers=3,
    )
    with safe_open(args.sidecar, framework="pt", device="cpu") as packed:
        assert packed.metadata()["source_fingerprint"] == fingerprint
        assert packed.metadata()["format"] == "pypto-deepseek-v4-stacked-v3-nz"
        layer_names = set(packed.keys())
    args.output.mkdir(parents=True, exist_ok=True)
    global_path = args.output / "global.pt"
    global_meta_path = args.output / "global-metadata.json"
    global_meta = {"format": "pypto-deepseek-global-nz-v1", "source_fingerprint": fingerprint}
    cached_global = (
        global_path.exists()
        and global_meta_path.exists()
        and json.loads(global_meta_path.read_text()) == global_meta
    )
    if args.phase == "prefill" and not cached_global:
        global_weights = weight_store.load_packed_global_weights(ranks=8)
        globals_ = {
            "embed_weight": global_weights.embed_weight,
            "lm_head_weight": utils.pack_nz(
                global_weights.lm_head_weight[:, : global_weights.lm_head_layout.vocab_per_rank].contiguous()
            ),
            "final_norm_w": global_weights.final_norm_weight,
            "hc_head_fn": global_weights.hc_head_fn,
            "hc_head_scale": global_weights.hc_head_scale,
            "hc_head_base": global_weights.hc_head_base,
        }
        temporary = global_path.with_suffix(".tmp")
        torch.save(globals_, temporary)
        temporary.replace(global_path)
        global_meta_path.write_text(json.dumps(global_meta, indent=2) + "\n")
    else:
        assert cached_global, "Prepare checkpoint globals before decode inputs"
        globals_ = torch.load(global_path, weights_only=True, mmap=True)
    prompt = torch.tensor(json.loads(args.prompt.read_text()), dtype=torch.int64)
    assert prompt.numel() == 128
    start = 0 if args.phase == "prefill" else 128
    specs = module.build_tensor_specs(start_pos=start, num_tokens=128 if start == 0 else 1, **BLOCKS)
    host, cache_specs = {}, {}
    for spec in specs:
        if spec.name in layer_names or spec.name in globals_:
            continue
        if spec.name in CACHES:
            cache_specs[spec.name] = {"shape": list(spec.shape), "dtype": spec.dtype}
            continue
        if spec.name in {"freqs_cos", "freqs_sin", "x_hc"}:
            continue
        host[spec.name] = spec.create_tensor()
    rope_rows = module.MAX_SEQ_LEN if args.phase == "prefill" else 256
    swa = utils.build_rope_tables(config.FLASH, 0, max_seq_len=rope_rows, dtype=torch.bfloat16)
    cmp = utils.build_rope_tables(config.FLASH, 4, max_seq_len=rope_rows, dtype=torch.bfloat16)
    for i, name in enumerate(("freqs_cos", "freqs_sin")):
        host[name] = torch.stack((swa[i], cmp[i])).unsqueeze(0).expand(8, -1, -1, -1).contiguous()
    host["num_tokens_per_owner"].zero_()
    host["num_tokens_per_owner"][0] = 128 if start == 0 else 1
    host["logit_row_indices"].fill_(-1)
    host["logit_row_indices"][0, 0] = 127 if start == 0 else 0
    if start == 0:
        cases = []
        for dtype in (torch.int8, torch.bfloat16):
            logical = (torch.arange(2 * 32 * 64).reshape(2, 32, 64) % 127).to(dtype)
            cases.append({"packed": utils.pack_nz(logical), "logical": logical})
        torch.save(cases, args.output / "nz-upload-check.pt")
        host["input_ids"].zero_()
        host["input_ids"][0, :128] = prompt.to(host["input_ids"].dtype)
        embedding = globals_["embed_weight"][prompt].float()
        host["x_hc"] = torch.zeros(8, 128, 4, 4096)
        host["x_hc"][0] = embedding.unsqueeze(1).expand(-1, 4, -1)
    else:
        # Use the same contiguous physical pages as the prefill owner. Fixture
        # defaults interleave eight independent requests and cannot be reused.
        physical = {
            "block_table": BLOCKS["ori_block_num"],
            "hca_cmp_block_table": BLOCKS["cmp_block_num"],
            "csa_cmp_block_table": BLOCKS["cmp_block_num"],
            "idx_block_table": BLOCKS["idx_block_num"],
            "hca_compress_state_block_table": BLOCKS["hca_state_block_num"],
            "csa_compress_state_block_table": BLOCKS["csa_state_block_num"],
            "csa_inner_compress_state_block_table": BLOCKS["inner_state_block_num"],
        }
        for name, blocks in physical.items():
            host[name].fill_(-1)
            host[name][:, 0] = torch.arange(host[name].shape[-1], dtype=host[name].dtype) % blocks
        host["position_ids"].zero_()
        host["position_ids"][:, 0] = start
        host["kv_seq_lens"].zero_()
        host["kv_seq_lens"][:, 0] = start + 1
        host["block_counts"].zero_()
        host["block_counts"][:, 0] = torch.tensor(list(physical.values()), dtype=torch.int32)
        host["input_ids"].zero_()
        host["sampling_temperatures"].zero_()
        host["sampling_top_ks"].fill_(1)
    if args.phase == "prefill":
        # CP prefill reserves larger per-layer workspaces than its logical
        # page tables. Decode must retain those physical layer strides.
        torch.save(
            {name: torch.zeros(spec["shape"][1:], dtype=spec["dtype"]) for name, spec in cache_specs.items()},
            args.output / "cache-zero.pt",
        )
    else:
        prefill = torch.load(args.output / "prefill.pt", weights_only=True, mmap=True)
        assert prefill["fingerprint"] == fingerprint
        for name, spec in cache_specs.items():
            assert spec["dtype"] == prefill["caches"][name]["dtype"]
            assert spec["shape"][2:] == prefill["caches"][name]["shape"][2:]
            assert spec["shape"][1] <= prefill["caches"][name]["shape"][1]
        cache_specs = prefill["caches"]
    torch.save(
        {"host": host, "caches": cache_specs, "fingerprint": fingerprint}, args.output / (args.phase + ".pt")
    )
    print(
        json.dumps({"phase": args.phase, "weights": len(layer_names), "caches": cache_specs}, default=str),
        flush=True,
    )


def forbid_compile(*args, **kwargs):
    raise RuntimeError("Device probe requires precompiled artifacts")


def check_abi(args):
    from pypto.ir.distributed_compiled_program import DistributedCompiledProgram  # noqa: PLC0415

    from examples.models.deepseek_v4_flash.runner import (  # noqa: PLC0415
        communication_templates,
        load_runtime_kernel,
    )

    globals_ = torch.load(args.output / "global.pt", weights_only=True, mmap=True)
    with safe_open(args.sidecar, framework="pt", device="cpu") as packed:
        shapes = {name: tuple(packed.get_slice(name).get_shape()) for name in packed.keys()}
    shapes.update(
        {name: tuple(t.shape) if name == "lm_head_weight" else (8, *t.shape) for name, t in globals_.items()}
    )
    checked = []
    modes = ("program", "kernel") if args.abi_execution == "both" else (args.abi_execution,)
    for mode in modes:
        phases = ("prefill", "decode")
        for phase in phases:
            data = torch.load(
                args.output / ("prefill.pt" if phase == "lm_head" else phase + ".pt"),
                weights_only=True,
                mmap=True,
            )
            actual = shapes | {k: tuple(t.shape) for k, t in data["host"].items()}
            actual.update({k: tuple(v["shape"]) for k, v in data["caches"].items()})
            directory = args.artifacts / f"{mode}-{args.runtime}-{phase}"
            if mode == "kernel" and phase == "prefill":
                directory = args.artifacts / f"kernel-{args.runtime}-prefill-head"
            if mode == "kernel":
                actual = {
                    k: shape if k == "num_tokens_per_owner" else shape[1:] for k, shape in actual.items()
                }
                actual.update(x_out=actual["hidden_out"], hidden_states=actual["hidden_out"])
                artifact = load_runtime_kernel(directory, args.runtime, phase)
                communication_templates(artifact)
                meta = artifact.metadata
                bindings = meta.comm_context_bindings
                params = meta.parameters[: bindings[0][0]]
                windows = {meta.parameters[index].name for _, index in bindings}
            else:
                params = DistributedCompiledProgram.from_dir(directory)._get_metadata()[0]
                windows = set()
            scalars = {
                "my_rank",
                "num_tokens",
                "request_length",
                "request_start",
                "active_request_owner",
            }
            for param in params:
                name = param.name.removesuffix("__ssa_v0")
                if name in windows or (mode == "kernel" and name in scalars):
                    continue
                assert name in actual, (mode, phase, name, "missing")
                shape = actual[name]
                assert len(param.shape) == len(shape), (mode, phase, name, param.shape, shape)
                for required, given in zip(param.shape, shape, strict=True):
                    if isinstance(required, int) and required >= 0:
                        assert required == given, (mode, phase, name, param.shape, shape)
            checked.append({"mode": mode, "phase": phase, "arguments": len(params)})
    suffix = "" if args.abi_execution == "both" else f"-{args.abi_execution}"
    (args.output / f"abi-{args.runtime}{suffix}.json").write_text(json.dumps(checked, indent=2) + "\n")
    print(json.dumps(checked), flush=True)


def check_nz_upload(args):
    import torch_npu  # noqa: PLC0415

    from examples.models.deepseek_v4_flash.dspark_experts import (  # noqa: PLC0415
        consume_native_expert_weights,
    )
    from examples.models.deepseek_v4_flash.weights import (  # noqa: PLC0415
        PackedNZStager,
        pack_transposed_expert_weight,
        physical_byte_view,
        upload_packed_nz,
    )

    torch_npu.npu.set_device(0)
    torch_npu.npu.config.allow_internal_format = True
    fixture = args.output / "nz-upload-check.pt"
    if not fixture.is_file():
        raise FileNotFoundError(f"Run prepare --phase prefill to generate {fixture}")
    cases = torch.load(fixture, weights_only=True)
    for case in cases:
        actual = upload_packed_nz(case["packed"], torch.device("npu:0"))
        assert torch_npu.get_npu_format(actual) == 29
        assert torch.equal(actual.cpu(), case["logical"])
        print(f"Native NZ physical upload passed: {case['logical'].dtype}", flush=True)
    device = torch.device("npu:0")
    for chunk_bytes in (cases[0]["packed"].nbytes, 768):
        stager = PackedNZStager(device, chunk_bytes)
        for case in (*cases, *reversed(cases)):
            actual = stager.upload(case["packed"])
            assert torch_npu.get_npu_format(actual) == 29
            assert torch.equal(actual.cpu(), case["logical"])
    print("Staged NZ upload passed exact, partial, and reused-buffer cases", flush=True)
    for case in cases:
        if case["logical"].dtype == torch.int8:
            logical = case["logical"].to(device)
            fused = torch.cat((logical, -logical), dim=1).transpose(1, 2).contiguous()
            native = torch_npu.npu_format_cast(fused, 29)
            gate, up = torch_npu.npu_format_cast(native, 2).chunk(2, dim=-1)
            for projection, expected in ((gate, case["packed"]), (up, -case["packed"])):
                actual = pack_transposed_expert_weight(projection)
                assert torch.equal(actual.cpu(), expected.reshape(-1).view(torch.uint8))
            gates = [case["logical"], case["logical"].flip(0)]
            ups = [-x for x in gates]
            downs = [x.transpose(1, 2).contiguous() for x in gates]
            native_down = [
                torch_npu.npu_format_cast(x.transpose(1, 2).contiguous().to(device), 29) for x in downs
            ]
            native_gate_up = [
                torch_npu.npu_format_cast(torch.cat((g, u), 1).transpose(1, 2).contiguous().to(device), 29)
                for g, u in zip(gates, ups, strict=True)
            ]
            banks = consume_native_expert_weights(native_down, native_gate_up)
            assert not native_down and not native_gate_up
            for key, source in (("routed_w1", gates), ("routed_w2", downs), ("routed_w3", ups)):
                assert torch_npu.get_npu_format(banks[key]) == 29
                assert torch.equal(banks[key].cpu(), torch.cat(source))
    print("Native expert conversion passed layer order, gate/up split, and physical NZ checks", flush=True)
    if args.large_upload:
        with safe_open(args.sidecar, framework="pt", device="cpu") as packed:
            source = packed.get_tensor("routed_w1")[0, :257]
            assert source.numel() > 2**31
            actual = upload_packed_nz(source, torch.device("npu:0"))
            assert torch_npu.get_npu_format(actual) == 29
            raw = source.view(torch.uint8).reshape(-1)
            chunk_bytes = 256 << 20
            for offset in range(0, source.nbytes, chunk_bytes):
                length = min(chunk_bytes, source.nbytes - offset)
                copied = physical_byte_view(actual, offset, length).cpu()
                assert torch.equal(copied, raw[offset : offset + length]), offset
            print(f"Large NZ upload passed: {source.nbytes} bytes", flush=True)


def reset_program_request(worker, resident, zeros, host, prepared, *, reset_caches):
    """Reset request state outside timing, retaining weights and communication domains."""
    if reset_caches:
        for name in prepared["prefill"]["caches"]:
            zero = zeros[name]
            for rank, shard in enumerate(resident[name].shards):
                worker.copy_to(shard.data_ptr, zero.data_ptr(), zero.nbytes, worker_id=rank)
    for phase, tensors in host.items():
        for name, tensor in tensors.items():
            tensor.copy_(prepared[phase]["host"][name])


def execute(args):
    from pypto.ir.distributed_compiled_program import (  # noqa: PLC0415
        DistributedCompiledProgram,
        DistributedConfig,
    )
    from pypto.runtime import (  # noqa: PLC0415
        StackedDeviceTensor,
    )
    from pypto.runtime.distributed_runner import DistributedWorker, ReadOnlyHostTensor  # noqa: PLC0415
    from pypto.runtime.kernel_compiler import (  # noqa: PLC0415
        KernelCompiler,
    )
    from pypto.runtime.runner import RunConfig  # noqa: PLC0415

    KernelCompiler.compile_incore = forbid_compile
    KernelCompiler.compile_orchestration = forbid_compile
    devices = [int(x) for x in os.environ["TASK_DEVICE"].split(",")]
    assert len(devices) == 8 and len(set(devices)) == 8
    runtime = {"tmr": "tensormap_and_ringbuffer", "hbg": "host_build_graph"}[args.runtime]
    programs = {
        phase: DistributedCompiledProgram.from_dir(
            args.artifacts / f"program-{args.runtime}-{phase}",
            distributed_config=DistributedConfig(device_ids=devices, runtime=runtime),
        )
        for phase in ("prefill", "decode")
    }
    prepared = {
        phase: torch.load(args.output / (phase + ".pt"), weights_only=True, mmap=True) for phase in programs
    }
    assert prepared["prefill"]["caches"] == prepared["decode"]["caches"], "Cache ABI mismatch"
    globals_ = torch.load(args.output / "global.pt", weights_only=True, mmap=True)
    # Explicit MAP_SHARED/PROT_READ satisfies the inherited host buffer
    # contract. Children upload immutable weights directly from this mapping.
    with args.sidecar.open("rb") as checkpoint:
        header_size = int.from_bytes(checkpoint.read(8), "little")
        header = json.loads(checkpoint.read(header_size))
        mapped = mmap.mmap(checkpoint.fileno(), 0, flags=mmap.MAP_SHARED, prot=mmap.PROT_READ)
    assert header["__metadata__"]["source_fingerprint"] == prepared["decode"]["fingerprint"]
    dtypes = {
        "I8": torch.int8,
        "I32": torch.int32,
        "I64": torch.int64,
        "F32": torch.float32,
        "BF16": torch.bfloat16,
    }
    layers = {}
    for name, entry in header.items():
        if name == "__metadata__":
            continue
        lo, hi = entry["data_offsets"]
        dtype = dtypes[entry["dtype"]]
        count = (hi - lo) // torch.empty((), dtype=dtype).element_size()
        layers[name] = torch.frombuffer(
            mapped, dtype=dtype, count=count, offset=8 + header_size + lo
        ).reshape(entry["shape"])
    host = {
        phase: {name: tensor.clone().share_memory_() for name, tensor in data["host"].items()}
        for phase, data in prepared.items()
    }
    names = {
        phase: [p.name.removesuffix("__ssa_v0") for p in program._get_metadata()[0]]
        for phase, program in programs.items()
    }
    expected = json.loads(args.reference.read_text())["rows"][0]["token_ids"]
    # TMR decode can retain more than 2 GiB in depth 2 while waiting for peers.
    # Budget that depth separately rather than increasing every arena.
    heap_gib = args.ring_heap_gib or ([8] if args.runtime == "hbg" else [2, 2, 4, 2])
    heap_bytes = tuple(size << 30 for size in heap_gib)
    heap_budget = heap_bytes[0] if len(heap_bytes) == 1 else heap_bytes
    run_config = RunConfig(
        ring_task_window=131072,
        ring_dep_pool=131072,
        ring_heap=heap_budget,
        enable_scope_stats=args.scope_stats,
    )
    with DistributedWorker(
        list(programs.values()),
        config=run_config,
        persistent=True,
        reset_persistent_windows=False,
        startup_timeout_s=120,
        inherited_host_tensors=[ReadOnlyHostTensor(t) for t in layers.values()],
    ) as worker:
        resident = {}
        for name, value in {**layers, **globals_}.items():
            replicated = name in globals_ and name != "lm_head_weight"
            if not replicated:
                resident[name] = worker.alloc_stacked_tensor(value)
                print(json.dumps({"uploaded": name}), flush=True)
                continue
            shards = []
            for rank in range(8):
                source = value if replicated else value[rank]
                shards.append(worker.alloc_tensor(source.shape, source.dtype, init=source, worker_id=rank))
            resident[name] = StackedDeviceTensor(shards, (8, *source.shape), range(8))
            print(json.dumps({"uploaded": name}), flush=True)
        for name in ("freqs_cos", "freqs_sin"):
            resident[name] = worker.alloc_stacked_tensor(host["prefill"][name])
            for phase_values in host.values():
                phase_values.pop(name)
        zeros = torch.load(args.output / "cache-zero.pt", weights_only=True, mmap=True)
        for name, spec in prepared["prefill"]["caches"].items():
            zero = zeros[name]
            shards = [worker.alloc_tensor(zero.shape, zero.dtype, init=zero, worker_id=r) for r in range(8)]
            resident[name] = StackedDeviceTensor(shards, spec["shape"], range(8))
        values = {phase: {**resident, **data} for phase, data in host.items()}
        rows = []
        for trial in range(args.warmups + args.rounds):
            reset_program_request(worker, resident, zeros, host, prepared, reset_caches=bool(trial))
            tokens, step_ms = [], []
            request_start = time.perf_counter()
            for step in range(16):
                phase = "prefill" if step == 0 else "decode"
                if step:
                    host[phase]["input_ids"][:, 0] = tokens[-1]
                    host[phase]["position_ids"][:, 0] = 127 + step
                    host[phase]["kv_seq_lens"][:, 0] = 128 + step
                    host[phase]["sampling_positions"].fill_(127 + step)
                before = time.perf_counter()
                worker.run(
                    programs[phase], *(values[phase][name] for name in names[phase]), config=run_config
                )
                step_ms.append((time.perf_counter() - before) * 1000)
                logits = host[phase]["logits"][0, 0]
                assert torch.isfinite(logits).all(), f"Nonfinite logits at step {step}"
                token = int(logits.argmax())
                tokens.append(token)
                if step == 0:
                    first_token_time = time.perf_counter()
                assert token == expected[step], (
                    f"First divergence at step {step}: {token} != {expected[step]}"
                )
            end = time.perf_counter()
            rows.append(
                {
                    "trial": trial + 1,
                    "warmup": trial < args.warmups,
                    "token_ids": tokens,
                    "step_ms": step_ms,
                    "wall_ms": (end - request_start) * 1000,
                    "ttft_ms": (first_token_time - request_start) * 1000,
                    "decode_ms_per_token": (end - first_token_time) * 1000 / 15,
                }
            )
            print(json.dumps({"request": rows[-1]}), flush=True)
    result = {
        "runtime": args.runtime,
        "ring_heap_bytes": heap_budget,
        "tokens": tokens,
        "step_ms": step_ms,
        "matches_native": all(row["token_ids"] == expected for row in rows),
        "warmups": args.warmups,
        "measurement_rounds": args.rounds,
        "rows": rows,
        "timing_scope": (
            "Host input updates, PROGRAM dispatch through completion, logits and greedy sampling; "
            "excludes cache reset"
        ),
    }
    suffix = "scope-result" if args.scope_stats else "result"
    result_path = args.result or args.output / f"program-{args.runtime}-{suffix}.json"
    result_path.write_text(json.dumps(result, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "run", "check-nz-upload", "check-abi"))
    parser.add_argument("--model-source", type=Path)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--sidecar", type=Path, required=True)
    parser.add_argument("--prompt", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--result", type=Path, help="Run report destination; prepared inputs remain unchanged"
    )
    parser.add_argument("--phase", choices=("prefill", "decode"))
    parser.add_argument("--runtime", choices=("hbg", "tmr"), default="tmr")
    parser.add_argument("--artifacts", type=Path)
    parser.add_argument("--abi-execution", choices=("both", "program", "kernel"), default="both")
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--large-upload", action="store_true")
    parser.add_argument("--scope-stats", action="store_true")
    parser.add_argument(
        "--ring-heap-gib",
        type=int,
        nargs="+",
        help="One heap budget or four per-depth budgets; defaults to HBG=8, TMR=2 2 4 2",
    )
    parser.add_argument("--warmups", type=int, default=0)
    parser.add_argument("--rounds", type=int, default=1)
    args = parser.parse_args()
    if args.warmups < 0 or args.rounds < 1:
        parser.error("Expected nonnegative warmups and positive rounds")
    if args.ring_heap_gib is not None and (
        len(args.ring_heap_gib) not in (1, 4) or any(size < 1 for size in args.ring_heap_gib)
    ):
        parser.error("Expected one or four positive ring heap budgets")
    torch.set_num_threads(2)
    {"prepare": prepare, "run": execute, "check-nz-upload": check_nz_upload, "check-abi": check_abi}[
        args.action
    ](args)


if __name__ == "__main__":
    main()
