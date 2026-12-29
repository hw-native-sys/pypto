# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""HOST scratch must be sized before dispatch arguments exist."""

import pypto.language as pl
import pytest
from pypto import ir
from pypto.backend import BackendType


@pytest.mark.parametrize("ascend_backend", [BackendType.Ascend910, BackendType.Ascend950], indirect=True)
@pytest.mark.parametrize("dynamic_scratch", [True, False])
def test_host_scratch_shape_before_worker_startup(tmp_path, ascend_backend, dynamic_scratch):
    # A tensor extent can share the spelling of the worker count without sharing its value.
    rows = pl.dynamic("world_size")
    extent = rows if dynamic_scratch else 3

    @pl.program
    class Program:
        @pl.function(level=pl.Level.CHIP, role=pl.Role.Orchestrator)
        def chip(self, x: pl.Tensor[[rows, 4], pl.FP32], scratch: pl.Tensor[[extent, 4], pl.FP32]):
            pass

        @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
        def host(self, x: pl.Tensor[[rows, 4], pl.FP32]):
            scratch = pl.create_tensor([extent, 4], dtype=pl.FP32)
            self.chip(x, scratch, worker=0)

    def compile_program():
        return ir.compile(
            Program,
            output_dir=str(tmp_path),
            backend_type=ascend_backend,
            distributed_config=ir.DistributedConfig(device_ids=[0, 1]),
            dump_passes=False,
            skip_ptoas=True,
        )

    if dynamic_scratch:
        with pytest.raises(ValueError, match="HOST scratch.*dimension 0.*before Worker"):
            compile_program()
    else:
        compiled = compile_program()
        code = (compiled.output_dir / "orchestration" / "host_orch.py").read_text()
        namespace = {}
        exec(code[code.index("def _intermediate_specs") : code.index("def host(")], namespace)
        [(_, shape, dtype)] = namespace["_intermediate_specs"]()
        assert (shape, dtype) == ((3, 4), "float32")


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
