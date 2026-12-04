# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Tests for Backend910 implementation."""

import tempfile
from pathlib import Path

import pypto.language as pl
import pytest
from pypto import ir
from pypto.backend import Backend910


class TestBackend910Construction:
    """Tests for 910 backend construction and basic properties."""

    def test_backend_910_construction(self):
        """Test Backend910 singleton instance."""
        backend = Backend910.instance()

        assert backend is not None
        assert backend.soc is not None
        assert backend.get_type_name() == "910"

        # Verify singleton behavior
        backend2 = Backend910.instance()
        assert backend is backend2

    def test_soc_structure(self):
        """Test SoC structure matches 910 specification."""
        backend = Backend910.instance()
        soc = backend.soc

        # 910 has 1 die with 24 AIC cores + 48 AIV cores = 72 total cores
        assert soc.total_die_count() == 1
        assert soc.total_core_count() == 24 + 48


class TestBackend910MemoryPath:
    """Tests for 910 backend memory path finding."""

    def test_find_mem_paths(self):
        """Test finding memory paths between different memory spaces."""
        backend = Backend910.instance()

        # Test cases: (from, to, expected_path)
        test_cases = [
            # DDR connections
            (
                ir.MemorySpace.DDR,
                ir.MemorySpace.Left,
                [ir.MemorySpace.DDR, ir.MemorySpace.Mat, ir.MemorySpace.Left],
            ),
            (ir.MemorySpace.DDR, ir.MemorySpace.Vec, [ir.MemorySpace.DDR, ir.MemorySpace.Vec]),
            # UB connections
            (ir.MemorySpace.Vec, ir.MemorySpace.DDR, [ir.MemorySpace.Vec, ir.MemorySpace.DDR]),
            # L1 connections
            (ir.MemorySpace.Mat, ir.MemorySpace.DDR, [ir.MemorySpace.Mat, ir.MemorySpace.DDR]),
            (ir.MemorySpace.Mat, ir.MemorySpace.Left, [ir.MemorySpace.Mat, ir.MemorySpace.Left]),
            (ir.MemorySpace.Mat, ir.MemorySpace.Right, [ir.MemorySpace.Mat, ir.MemorySpace.Right]),
            (ir.MemorySpace.Mat, ir.MemorySpace.Bias, [ir.MemorySpace.Mat, ir.MemorySpace.Bias]),
            (
                ir.MemorySpace.DDR,
                ir.MemorySpace.Bias,
                [ir.MemorySpace.DDR, ir.MemorySpace.Mat, ir.MemorySpace.Bias],
            ),
            # Acc connections
            (ir.MemorySpace.Acc, ir.MemorySpace.Mat, [ir.MemorySpace.Acc, ir.MemorySpace.Mat]),
            (ir.MemorySpace.Acc, ir.MemorySpace.DDR, [ir.MemorySpace.Acc, ir.MemorySpace.DDR]),
            # Same memory
            (ir.MemorySpace.Mat, ir.MemorySpace.Mat, [ir.MemorySpace.Mat]),
        ]

        for from_mem, to_mem, expected_path in test_cases:
            path = backend.find_mem_path(from_mem, to_mem)
            assert path == expected_path, (
                f"Path from {from_mem} to {to_mem} should be {expected_path}, got {path}"
            )


class TestBackend910MemorySize:
    """Tests for 910 backend memory size calculation."""

    def test_get_mem_sizes(self):
        """Test getting memory sizes for different memory types."""
        backend = Backend910.instance()

        # Test cases: (memory_type, expected_size_in_KB)
        test_cases = [
            (ir.MemorySpace.Left, 64),  # 64KB per AIC core
            (ir.MemorySpace.Right, 64),  # 64KB per AIC core
            (ir.MemorySpace.Acc, 128),  # 128KB per AIC core
            (ir.MemorySpace.Mat, 512),  # 512KB per AIC core
            (ir.MemorySpace.Bias, 1),  # 1KB Bias table per AIC core
            # Safe Vec UB is capped at 184KB (192KB physical) per pto-isa#170;
            # restore to 192 once PTO-ISA stops reserving the top ~8KB.
            (ir.MemorySpace.Vec, 184),  # 184KB safe per AIV core (192KB physical)
            (ir.MemorySpace.DDR, 0),  # DDR not in core memory
        ]

        for mem_type, expected_kb in test_cases:
            mem_size = backend.get_mem_size(mem_type)
            expected_size = expected_kb * 1024
            assert mem_size == expected_size, (
                f"Memory size for {mem_type} should be {expected_kb}KB ({expected_size} bytes), "
                f"got {mem_size} bytes"
            )


class TestBackend910MemoryHierarchy:
    """Tests for 910 memory hierarchy configuration."""

    def test_memory_hierarchy_connections(self):
        """Test memory hierarchy connections are correctly configured."""
        backend = Backend910.instance()

        # Test cases: (from, to, expected_path_length)
        test_cases = [
            # Direct connections (length 2)
            (ir.MemorySpace.DDR, ir.MemorySpace.Vec, 2),
            (ir.MemorySpace.DDR, ir.MemorySpace.Mat, 2),
            (ir.MemorySpace.Vec, ir.MemorySpace.DDR, 2),
            (ir.MemorySpace.Mat, ir.MemorySpace.Left, 2),
            (ir.MemorySpace.Mat, ir.MemorySpace.Right, 2),
            (ir.MemorySpace.Mat, ir.MemorySpace.Bias, 2),
            (ir.MemorySpace.Mat, ir.MemorySpace.Scaling, 2),
            (ir.MemorySpace.Acc, ir.MemorySpace.Mat, 2),
            (ir.MemorySpace.Acc, ir.MemorySpace.DDR, 2),
        ]

        for from_mem, to_mem, expected_len in test_cases:
            path = backend.find_mem_path(from_mem, to_mem)
            assert len(path) == expected_len, (
                f"Path from {from_mem} to {to_mem} should have length {expected_len}, got {len(path)}: {path}"
            )
            assert path[0] == from_mem, f"Path should start with {from_mem}"
            assert path[-1] == to_mem, f"Path should end with {to_mem}"


class TestBackend910L0Tiling:
    """Tests for the L0-tiling parameters exposed on the 910 BackendHandler.

    These accessors feed ChooseL0Tile / AutoTileMatmulL0; their values must match
    the 910 SoC AIC core memory layout (Create910SoC).
    """

    def test_l0_capacities_match_soc(self):
        backend = Backend910.instance()
        handler = backend.get_handler()

        assert handler.get_capacity_bytes(ir.MemorySpace.Left) == 64 * 1024
        assert handler.get_capacity_bytes(ir.MemorySpace.Right) == 64 * 1024
        assert handler.get_capacity_bytes(ir.MemorySpace.Acc) == 128 * 1024
        assert handler.get_capacity_bytes(ir.MemorySpace.Bias) == 1 * 1024
        assert handler.get_capacity_bytes(ir.MemorySpace.Mat) == 512 * 1024

        # Mirrors Backend.get_mem_size for the corresponding spaces (per-core).
        assert handler.get_capacity_bytes(ir.MemorySpace.Left) == backend.get_mem_size(ir.MemorySpace.Left)
        assert handler.get_capacity_bytes(ir.MemorySpace.Right) == backend.get_mem_size(ir.MemorySpace.Right)
        assert handler.get_capacity_bytes(ir.MemorySpace.Acc) == backend.get_mem_size(ir.MemorySpace.Acc)
        assert handler.get_capacity_bytes(ir.MemorySpace.Bias) == backend.get_mem_size(ir.MemorySpace.Bias)
        assert handler.get_capacity_bytes(ir.MemorySpace.Mat) == backend.get_mem_size(ir.MemorySpace.Mat)

    def test_l0_fractal_alignment_default(self):
        handler = Backend910.instance().get_handler()
        assert handler.get_l0_fractal_alignment() == 16

    def test_l0c_physical_m_alignment(self):
        handler = Backend910.instance().get_handler()
        assert handler.get_l0c_m_alignment(pl.INT32) == 32
        assert handler.get_l0c_m_alignment(pl.FP32) == 16

    def test_mat_to_bias_move_dtype_contract(self):
        handler = Backend910.instance().get_handler()
        assert handler.supports_mat_to_bias_move(pl.INT32, pl.INT32)
        assert handler.supports_mat_to_bias_move(pl.FP32, pl.FP32)
        assert handler.supports_mat_to_bias_move(pl.FP16, pl.FP32)
        assert not handler.supports_mat_to_bias_move(pl.FP16, pl.FP16)
        assert not handler.supports_mat_to_bias_move(pl.BF16, pl.FP32)

    def test_min_l0_tile_dim_default(self):
        handler = Backend910.instance().get_handler()
        assert handler.get_min_l0_tile_dim() == 16


class TestBackend910Serialization:
    """Tests for 910 backend serialization."""

    def test_export_backend(self):
        """Test exporting Backend910 singleton."""
        backend = Backend910.instance()

        with tempfile.NamedTemporaryFile(suffix=".msgpack", delete=False) as f:
            temp_path = f.name

        try:
            # Export backend (singleton can be serialized for inspection)
            backend.export_to_file(temp_path)

            # Verify file was created
            assert Path(temp_path).exists()
        finally:
            Path(temp_path).unlink()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
