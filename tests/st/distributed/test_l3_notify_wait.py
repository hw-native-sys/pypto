# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""L3 distributed st: ``pld.system.notify`` / ``pld.system.wait`` handshake.

End-to-end exercise of the N6 cross-rank signalling primitives, isolated
from the data path (``remote_load`` is used only to read a signal cell
back for the golden — there is no data shuffle here):

* Each rank ``r`` adds a distinct ``tag = r + 1`` into its **peer**'s
  signal cell via ``pld.system.notify(..., op=pld.NotifyOp.AtomicAdd)`` with
  ``peer = (r + 1) % nranks``.
* Each rank then ``pld.system.wait(..., cmp=pld.WaitCmp.Ge, expected=1)``
  on its **own** signal cell — blocking until the rank that targets it
  (``r' = (r - 1) % nranks``) has run its notify. This is the barrier the
  test is really validating.
* After the barrier, rank ``r`` reads its own cell with
  ``pl.read(signal, ...)`` and writes the received tag to ``outputs[r]``.

Golden: ``outputs[r] == ((r - 1) % nranks) + 1``. For 2 ranks rank 0 reads
rank 1's tag (2) and rank 1 reads rank 0's tag (1), so ``outputs == [2, 1]``.
A missing/incorrect wait would let the read race ahead of the peer's notify
and observe the zero-initialised cell.

The transient test dispatches three times with fresh counters. For retained
windows the wait threshold may already be satisfied, so check the cumulative
signal only after both ranks have completed the Run.

Runs on 2 devices via ``@pytest.mark.multi_card(2)``.
"""

import sys
from concurrent.futures import ThreadPoolExecutor

import pypto.language as pl
import pypto.language.distributed as pld
import pytest
import torch
from harness import st
from pypto.ir import DistributedCompiledProgram


def _build_signal_handshake_program():
    """Build the notify/wait handshake program at call time.

    Deferred construction lets this file collect even if the embedded body
    is rejected by the parser.
    """

    @pl.program
    class SignalHandshake:
        @pl.function(type=pl.FunctionType.InCore)
        def barrier_step(
            self,
            signal: pl.InOut[pld.DistributedTensor[[1, 1], pl.INT32]],
            out: pl.Out[pl.Tensor[[1, 1], pl.INT32]],
            peer: pl.Scalar[pl.INT32],
            tag: pl.Scalar[pl.INT32],
        ):
            # Phase 1: add our tag into the peer's signal cell.
            pld.system.notify(
                target=signal,
                peer=peer,
                offsets=[0, 0],
                value=tag,
                op=pld.NotifyOp.AtomicAdd,
            )

            # Phase 2: barrier — block until our own cell has been written by
            # the rank whose peer is us (its tag is >= 1).
            pld.system.wait(
                signal=signal,
                offsets=[0, 0],
                expected=1,
                cmp=pld.WaitCmp.Ge,
            )

            # Phase 3: read our own cell back locally and surface the received
            # tag as the output. Scalar read/write avoids the 32-byte tile
            # alignment constraint that a ``pl.load([1, 1])`` of a 4-byte
            # INT32 cell would otherwise hit.
            val: pl.Scalar[pl.INT32] = pl.read(signal, [0, 0])
            pl.write(out, [0, 0], val)

        @pl.function(type=pl.FunctionType.Orchestration)
        def chip_orch(
            self,
            signal: pl.InOut[pld.DistributedTensor[[1, 1], pl.INT32]],
            out: pl.Out[pl.Tensor[[1, 1], pl.INT32]],
            peer: pl.Scalar[pl.INT32],
            tag: pl.Scalar[pl.INT32],
        ):
            self.barrier_step(signal, out, peer, tag)

        @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
        def host_orch(
            self,
            outputs: pl.Out[pl.Tensor[[2, 1, 1], pl.INT32]],
        ) -> pl.Tensor[[2, 1, 1], pl.INT32]:
            signal_buf = pld.alloc_window_buffer(pl.INT32.get_byte())  # 1×1 × INT32

            for r in pl.range(pld.world_size()):
                signal = pld.window(signal_buf, [1, 1], dtype=pl.INT32)
                # peer = (r + 1) % nranks; tag = r + 1.
                self.chip_orch(signal, outputs[r], (r + 1) % pld.world_size(), r + 1, device=r)
            return outputs

    return SignalHandshake


_SIGNAL_HANDSHAKE_CASE = st.case(
    _build_signal_handshake_program,
    inputs={"outputs": st.zeros((2, 1, 1), pl.INT32)},
    golden=lambda _t: torch.tensor([[[2]], [[1]]], dtype=torch.int32),
    rtol=0,
    atol=0,
    name="l3_notify_wait_signal_handshake",
)


@pytest.mark.multi_card(2)
class TestL3NotifyWait:
    """L3 distributed runtime: cross-rank notify/wait handshake."""

    @staticmethod
    def _assert_signal_exchange(outputs):
        # Rank r reads the tag written by rank (r-1) % nranks (= r-1+1 = r),
        # i.e. for nranks=2: rank 0 sees 2, rank 1 sees 1.
        expected = torch.tensor([[[2]], [[1]]], dtype=torch.int32)
        got = outputs.flatten().tolist()
        assert torch.equal(outputs, expected), f"notify/wait handshake mismatch: got {got}"

    @st.cases(_SIGNAL_HANDSHAKE_CASE)
    def test_signal_exchange(self, case_run):
        case_run.assert_passed()

    @pytest.mark.stages("compile")
    @st.cases(_SIGNAL_HANDSHAKE_CASE)
    def test_transient_signal_exchange_gets_fresh_window_contents(self, case_run):
        """Simpler releases each transient domain, so counters start at zero on each Run."""
        compiled = case_run.compiled
        outputs = torch.zeros((2, 1, 1), dtype=torch.int32).share_memory_()

        with compiled.prepare(persistent=False) as worker:
            allocation_count_before = worker._w._next_alloc_id
            for _ in range(3):
                outputs.zero_()
                worker(outputs)
                self._assert_signal_exchange(outputs)
                assert not worker._w.live_domains
            assert worker._w._next_alloc_id - allocation_count_before == 3

    @pytest.mark.stages("compile")
    @st.cases(_SIGNAL_HANDSHAKE_CASE)
    def test_replace_releases_only_the_old_signal_domain(self, case_run):
        compiled = case_run.compiled
        replacement = DistributedCompiledProgram.from_dir(
            compiled.output_dir, distributed_config=compiled._distributed_config
        )
        outputs = torch.zeros((2, 1, 1), dtype=torch.int32).share_memory_()
        with compiled.prepare(persistent=True) as worker:
            worker(outputs)
            self._assert_signal_exchange(outputs)
            (old,) = worker._w.live_domains.values()
            worker.replace_program(compiled, replacement, unregister_old=True)
            assert old.freed
            outputs.zero_()
            worker(outputs)
            self._assert_signal_exchange(outputs)
            (new,) = worker._w.live_domains.values()
            assert new.name != old.name
        assert new.freed

    @pytest.mark.stages("compile")
    @st.cases(_SIGNAL_HANDSHAKE_CASE)
    def test_persistent_signal_accumulates_across_runs(self, case_run):
        """Reuse one domain across submitters after the first Run finishes."""
        from pypto.runtime.distributed_runner import local_l2_transport  # noqa: PLC0415

        compiled = case_run.compiled
        outputs = torch.zeros((2, 1, 1), dtype=torch.int32).share_memory_()
        with compiled.prepare(persistent=True) as worker:
            native = worker._w
            if compiled.platform in ("a2a3", "a2a3sim") and local_l2_transport(domains=True) is None:
                assert worker._uses_direct_mpi
            worker(outputs)
            self._assert_signal_exchange(outputs)
            (first,) = native.live_domains.values()
            with ThreadPoolExecutor(max_workers=1) as pool:
                pool.submit(worker, outputs).result()
            (second,) = native.live_domains.values()
            assert first is second

            def verify(orch, _args, _config):
                for rank, expected in enumerate((4, 2)):
                    data = orch.copy_from_domain(second, rank, 4, buffer=second.buffers[0].name)
                    assert int.from_bytes(data, byteorder="little", signed=True) == expected

            native.run(native.register(verify, kind="orch"))
        assert first.freed


if __name__ == "__main__":
    pytest.main([__file__, "-v", *sys.argv[1:]])
