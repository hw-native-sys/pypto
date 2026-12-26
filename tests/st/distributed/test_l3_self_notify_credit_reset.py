# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""L3 distributed st: self-clearing credit-barrier ISA primitives.

Validates, with no compiler involvement, the two riskiest assumptions behind
the self-clearing credit-barrier protocol proposed for issue #2156 (see
``pld.tensor.*`` collectives' ``EmitEpilogueReset``):

1. **Negative ``AtomicAdd`` is legal.** ``pld.system.notify`` accepts a
   negative ``value`` and it is applied as a genuine signed atomic add.
2. **Self-addressed notify (``peer == my_rank``) lands on the same cell as a
   remote notify.** If it resolved to a different address, a rank's own
   epilogue reset would not affect the value its peers read, and this test's
   golden would read back the un-reset credit total instead of 0.

Each rank:

* notifies its peer's signal cell with ``AtomicAdd(+1)``, ``REPS`` times —
  mirroring one ``EmitBarrier`` notify per barrier a composite collective
  issues;
* waits for its own cell to reach ``>= REPS`` (an ordinary barrier, so the
  self-notify below is provably not racing the peer's writes);
* self-notifies its own cell with a single ``AtomicAdd(-REPS)`` — exactly the
  shape of ``LoweringBuilder::EmitEpilogueReset``'s reset notify;
* reads its own cell back.

Golden: ``outputs[r] == 0`` for every rank — the peer's ``REPS`` credits and
the rank's own ``-REPS`` self-notify must land on the identical memory cell
and cancel exactly.

Runs on 2 devices via ``@pytest.mark.multi_card(2)``.
"""

import sys

import pypto.language as pl
import pypto.language.distributed as pld
import pytest
import torch
from harness import st

_REPS = 4


def _build_self_notify_credit_reset_program():
    """Build the self-notify credit-reset program at call time.

    Deferred construction lets this file collect even if the embedded body
    is rejected by the parser.
    """

    @pl.program
    class SelfNotifyCreditReset:
        @pl.function(type=pl.FunctionType.InCore)
        def credit_and_reset(
            self,
            signal: pl.InOut[pld.DistributedTensor[[1, 1], pl.INT32]],
            out: pl.Out[pl.Tensor[[1, 1], pl.INT32]],
            peer: pl.Scalar[pl.INT32],
            my_rank: pl.Scalar[pl.INT32],
        ):
            # Phase 1: notify the peer REPS times — one AtomicAdd(+1) per
            # notify, mirroring one barrier's worth of credit per iteration.
            for _ in pl.unroll(_REPS):
                pld.system.notify(
                    target=signal,
                    peer=peer,
                    offsets=[0, 0],
                    value=1,
                    op=pld.NotifyOp.AtomicAdd,
                )

            # Phase 2: ordinary barrier — wait until our own cell has
            # accumulated all REPS credits from the rank whose peer is us.
            # This rules out the self-notify below racing the peer's writes.
            pld.system.wait(
                signal=signal,
                offsets=[0, 0],
                expected=_REPS,
                cmp=pld.WaitCmp.Ge,
            )

            # Phase 3: self-notify — subtract REPS from our OWN cell in one
            # AtomicAdd, exactly the shape of EmitEpilogueReset's reset
            # notify. peer=my_rank means this targets the local window, not
            # a remote one.
            # The value must have explicit INT32 dtype to match the signal
            # element type (pto.comm.tnotify verifies this at ptoas level).
            neg_reps: pl.Scalar[pl.INT32] = pl.const(-4, pl.INT32)  # -_REPS typed
            pld.system.notify(
                target=signal,
                peer=my_rank,
                offsets=[0, 0],
                value=neg_reps,
                op=pld.NotifyOp.AtomicAdd,
            )

            # Phase 4: read our own cell back. If the self-notify landed on a
            # different address than the peer's remote adds (the one risk
            # this ST exists to rule out), this reads REPS instead of 0.
            val: pl.Scalar[pl.INT32] = pl.read(signal, [0, 0])
            pl.write(out, [0, 0], val)

        @pl.function(type=pl.FunctionType.Orchestration)
        def chip_orch(
            self,
            signal: pl.InOut[pld.DistributedTensor[[1, 1], pl.INT32]],
            out: pl.Out[pl.Tensor[[1, 1], pl.INT32]],
            peer: pl.Scalar[pl.INT32],
            my_rank: pl.Scalar[pl.INT32],
        ):
            self.credit_and_reset(signal, out, peer, my_rank)

        @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
        def host_orch(
            self,
            outputs: pl.Out[pl.Tensor[[2, 1, 1], pl.INT32]],
        ) -> pl.Tensor[[2, 1, 1], pl.INT32]:
            signal_buf = pld.alloc_window_buffer(pl.INT32.get_byte())  # 1x1 x INT32

            for r in pl.range(pld.world_size()):
                signal = pld.window(signal_buf, [1, 1], dtype=pl.INT32)
                self.chip_orch(signal, outputs[r], (r + 1) % pld.world_size(), r, device=r)
            return outputs

    return SelfNotifyCreditReset


_SELF_NOTIFY_CREDIT_RESET_CASE = st.case(
    _build_self_notify_credit_reset_program,
    inputs={"outputs": st.zeros((2, 1, 1), pl.INT32)},
    golden=lambda _t: torch.zeros((2, 1, 1), dtype=torch.int32),
    rtol=0,
    atol=0,
    name="l3_self_notify_credit_reset",
)


@pytest.mark.multi_card(2)
class TestL3SelfNotifyCreditReset:
    """L3 distributed runtime: self-clearing credit-barrier ISA primitives."""

    @staticmethod
    def _assert_zeroed(outputs):
        expected = torch.zeros((2, 1, 1), dtype=torch.int32)
        got = outputs.flatten().tolist()
        assert torch.equal(outputs, expected), (
            f"self-notify credit reset mismatch: got {got}, want all-zero "
            f"(peer's {_REPS} credits must cancel this rank's own -{_REPS} self-notify)"
        )

    @st.cases(_SELF_NOTIFY_CREDIT_RESET_CASE)
    def test_self_notify_credit_reset(self, case_run):
        case_run.assert_passed()

    @pytest.mark.platforms("a2a3sim")
    @pytest.mark.stages("compile")
    @st.cases(_SELF_NOTIFY_CREDIT_RESET_CASE)
    def test_exported_host_reuses_worker_domain(self, case_run, test_config):
        """A caller-owned Worker retains the self-clearing window until release or close."""
        from pypto.runtime.distributed_runner import local_l2_transport  # noqa: PLC0415
        from simpler import Worker, WorkerSpec  # noqa: PLC0415

        compiled = case_run.compiled
        exported = compiled.get_simpler_callable()
        outputs = torch.empty((2, 1, 1), dtype=torch.int32).share_memory_()
        tensors = {exported.parameter_names[0]: outputs}
        if exported.alloc_intermediates is not None:
            exported.alloc_intermediates(tensors, world_size=2)

        device_ids = compiled._distributed_config.device_ids
        children = [WorkerSpec(2, device_id=device_id) for device_id in device_ids]
        with Worker(
            WorkerSpec(3, children=children),
            platform=test_config.platform,
            runtime=exported.runtime_name,
            transport=local_l2_transport(domains=True) or "auto",
        ) as worker:
            chips = {name: worker.register(chip) for name, chip in exported.chip_callables.items()}
            worker.init()
            from pypto.runtime.distributed_runner import bind_host_tensors  # noqa: PLC0415

            bound = bind_host_tensors(worker, tensors)

            def dispatch(**options):
                outputs.fill_(-1)
                callback = exported.bind(
                    tensors=bound,
                    callables=chips,
                    sub_ids={},
                    keepalive=[],
                    world_size=2,
                    **options,
                )
                entry = worker.register(callback, kind="orch")
                try:
                    worker.run(entry)
                finally:
                    worker.unregister(entry)
                self._assert_zeroed(outputs)
                return worker.live_domains.get(options.get("domain_prefix", "") + "comm_d0")

            assert dispatch(persistent=False) is None
            first = dispatch()
            assert first is not None and dispatch() is first
            other = dispatch(domain_prefix="other:")
            assert other is not None and other is not first
            first.release()
            assert first.freed
            replacement = dispatch()
            assert replacement is not None and replacement is not first
        assert replacement.freed and other.freed

    @pytest.mark.stages("compile")
    @st.cases(_SELF_NOTIFY_CREDIT_RESET_CASE)
    def test_persistent_self_notify_credit_reset_without_window_reset(self, case_run):
        """The device credit protocol clears each signal before the next dispatch."""
        compiled = case_run.compiled
        outputs = torch.zeros((2, 1, 1), dtype=torch.int32).share_memory_()

        with compiled.prepare(persistent=True) as worker:
            for _ in range(3):
                outputs.zero_()
                worker(outputs)
                self._assert_zeroed(outputs)


if __name__ == "__main__":
    pytest.main([__file__, "-v", *sys.argv[1:]])
