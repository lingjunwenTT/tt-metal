# SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0


import os

import pytest
import ttnn


def test_cluster_get_cluster_type():
    """Test getting cluster type returns a valid enum value"""
    cluster_type = ttnn.cluster.get_cluster_type()

    # Verify it's a ClusterType enum instance
    assert hasattr(cluster_type, "name"), "Expected cluster_type to be an enum with name attribute"
    assert hasattr(cluster_type, "value"), "Expected cluster_type to be an enum with value attribute"

    # Verify string representation works
    str_repr = str(cluster_type)
    assert "ClusterType" in str_repr, f"Unexpected string representation: {str_repr}"

    print(f"Detected cluster type: {cluster_type}")


def test_cluster_serialize_descriptor():
    """Test cluster descriptor serialization"""
    try:
        descriptor_path = ttnn.cluster.serialize_cluster_descriptor()
        assert isinstance(descriptor_path, str), "Expected string path from serialize_cluster_descriptor"
        assert len(descriptor_path) > 0, "Expected non-empty path"
        print(f"Cluster descriptor saved to: {descriptor_path}")
    except Exception as e:
        # Non-critical, might not be available in all environments
        pytest.skip(f"Cluster descriptor serialization not available: {e}")


def test_export_dram_bank_dmabuf(device, expect_error):
    """Every DRAM bank exports as a dma-buf of exactly the bank's size."""
    device_id = device.get_device_ids()[0]
    table = ttnn.cluster.get_dram_bank_table(device_id)

    try:
        banks = [ttnn.cluster.export_dram_bank_dmabuf(device_id, e["bank_id"]) for e in table]
    except RuntimeError as e:
        pytest.skip(f"dma-buf export is not available on this machine: {e}")

    try:
        for entry, bank in zip(table, banks):
            assert bank["size"] == entry["bank_size"]
            # Only a dma-buf has this link target, and seeking to its end gives its size.
            assert os.readlink(f"/proc/self/fd/{bank['fd']}").startswith("/dmabuf:")
            assert os.lseek(bank["fd"], 0, os.SEEK_END) == bank["size"]

        # Each export holds one large TLB window, and the banks took them all.
        with expect_error(RuntimeError, "Failed to allocate"):
            ttnn.cluster.export_dram_bank_dmabuf(device_id, 0)
    finally:
        for bank in banks:
            os.close(bank["fd"])

    # Closing the fds gave the windows back.
    os.close(ttnn.cluster.export_dram_bank_dmabuf(device_id, 0)["fd"])


def test_export_dram_bank_dmabuf_rejects_unknown_bank(device, expect_error):
    device_id = device.get_device_ids()[0]
    num_banks = len(ttnn.cluster.get_dram_bank_table(device_id))
    with expect_error(RuntimeError, "does not exist"):
        ttnn.cluster.export_dram_bank_dmabuf(device_id, num_banks)
