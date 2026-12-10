# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Runtime-only placement for L3 programs; never part of compiled artifact metadata."""

from dataclasses import dataclass
from ipaddress import IPv4Address
from itertools import groupby


def _device_id(value: int) -> int:
    if type(value) is not int or not 0 <= value < 2**31:
        raise ValueError("device_id must be a non-negative int32")
    return value


@dataclass(frozen=True)
class RemoteChipTarget:
    """One MPI-hosted card, using the parent program's platform and runtime.

    Args:
        host: IPv4 address reachable by the MPI launcher and peer hosts.
        device_id: Device index in the remote host's CANN namespace.
    """

    host: str
    device_id: int

    def __post_init__(self) -> None:
        if not isinstance(self.host, str):  # pyright: ignore[reportUnnecessaryIsInstance] -- mistyped-input guard
            raise TypeError("host must be an IPv4 address string")
        IPv4Address(self.host)
        _device_id(self.device_id)


@dataclass(frozen=True)
class DistributedDeployment:
    """Ordered local cards followed by ordered remote cards.

    Logical rank is the position in this sequence, independent of the host's
    device index. Cards for the same remote host form one contiguous group.

    Args:
        local_device_ids: Device indices on the controller host.
        remote_chips: Ordered MPI-hosted cards.
        comm_profile: Simpler communication profile, such as a3-fabric-v1 or sim.
        controller_host: IPv4 address through which the L2 ranks reach the controller.
    """

    local_device_ids: tuple[int, ...]
    remote_chips: tuple[RemoteChipTarget, ...] = ()
    comm_profile: str = "a3-fabric-v1"
    controller_host: str = "127.0.0.1"

    def __post_init__(self) -> None:
        local = tuple(_device_id(device) for device in self.local_device_ids)
        remote = tuple(self.remote_chips)
        if len(set(local)) != len(local):
            raise ValueError("local_device_ids must be distinct")
        if any(
            not isinstance(target, RemoteChipTarget)  # pyright: ignore[reportUnnecessaryIsInstance]
            for target in remote
        ):
            raise TypeError("remote_chips must contain RemoteChipTarget values")
        identities = [(IPv4Address(target.host), target.device_id) for target in remote]
        if len(set(identities)) != len(identities):
            raise ValueError("a remote host/device pair may appear only once")
        controller = IPv4Address(self.controller_host)
        if remote and controller.is_loopback:
            raise ValueError("remote placement requires a reachable controller_host")
        if any(host == controller for host, _ in identities):
            raise ValueError("cards on controller_host belong in local_device_ids")
        groups = tuple(host for host, _ in groupby(remote, key=lambda target: target.host))
        if len(set(groups)) != len(groups):
            raise ValueError("remote cards for each host must be grouped together")
        if not local and not remote:
            raise ValueError("deployment must contain at least one card")
        if self.comm_profile not in ("a3-fabric-v1", "sim"):
            raise ValueError("comm_profile must be a3-fabric-v1 or sim")
        object.__setattr__(self, "local_device_ids", local)
        object.__setattr__(self, "remote_chips", remote)

    @property
    def remote_devices(self) -> dict[str, tuple[int, ...]]:
        """Card placement in the per-host format accepted by Simpler Worker."""
        return {
            host: tuple(target.device_id for target in cards)
            for host, cards in groupby(self.remote_chips, key=lambda target: target.host)
        }

    @property
    def world_size(self) -> int:
        """Number of logical ranks, including remote cards."""
        return len(self.local_device_ids) + len(self.remote_chips)
