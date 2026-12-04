# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Select at most eight indices from the first chooser invocation of one contract."""

import random
import sys
from pathlib import Path


def select(lines):
    begin = next(i for i, line in enumerate(lines) if line.startswith("begin "))
    end = next(i for i in range(begin + 1, len(lines)) if lines[i].startswith("end "))
    automatic = int(lines[end].split()[1])
    rows = [line.split() for line in lines[begin + 1 : end]]
    ranked = sorted(rows, key=lambda r: (float(r[7]), int(r[0])))
    picks = [automatic]

    def add(row):
        idx = int(row[0])
        if idx not in picks and len(picks) < 8:
            picks.append(idx)

    # Reserve a slot for an unbiased draw outside the top 20 when available.
    if len(ranked) > 20:
        add(random.Random(101).choice(ranked[20:]))
    for stationarity in "ABC":
        representative = next((r for r in ranked if r[4] == stationarity), None)
        if representative is not None:
            add(representative)
    m, n, k = map(int, lines[begin].split()[1:4])
    for predicate in (lambda r: m % int(r[1]) or n % int(r[2]), lambda r: int(r[3]) < k):
        representative = next((r for r in ranked if predicate(r)), None)
        if representative is not None:
            add(representative)
    for row in ranked:
        add(row)
    return picks


if __name__ == "__main__":
    for index in select(Path(sys.argv[1]).read_text().splitlines()):
        print(index)
