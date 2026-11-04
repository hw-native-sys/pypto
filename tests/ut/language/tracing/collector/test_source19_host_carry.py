# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Source19 carry boundaries exercised through the portable collector."""

import pytest
from test_portability import host_carry_runtime


def test_nested_lazy_while_captures_at_activation_and_restores_outer_boundary(host_carry_runtime):
    runtime, staged_value = host_carry_runtime
    runtime.vars.outer = 1
    runtime.begin_for("loop")
    runtime.vars.scratch = 2
    predicates = iter((True, staged_value))

    def predicate():
        return next(predicates)

    assert runtime.eval_bool(predicate)
    assert runtime.host_carried("outer")
    assert not runtime.host_carried("scratch")
    runtime.vars.before_activation = 3
    assert runtime.eval_bool(predicate)
    assert runtime.host_carried("scratch")
    assert runtime.host_carried("before_activation")
    runtime.vars.after_activation = 4
    assert not runtime.host_carried("after_activation")
    assert not runtime.eval_bool(predicate)
    runtime.exit_construct()
    assert runtime.host_carried("outer")
    assert not runtime.host_carried("scratch")
    assert not runtime.host_carried("before_activation")
    runtime.exit_construct()
    assert not runtime.host_carried("outer")
    runtime.close()


def test_carry_snapshot_survives_current_binding_kind_changes(host_carry_runtime):
    runtime, staged_value = host_carry_runtime
    runtime.vars.carried = 1
    runtime.vars.staged = staged_value
    runtime.begin_for("loop")
    runtime.vars.carried = staged_value
    runtime.vars.staged = 2
    assert runtime.host_carried("carried")
    assert not runtime.host_carried("staged")
    runtime.exit_construct()
    assert not runtime.host_carried("carried")
    runtime.close()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
