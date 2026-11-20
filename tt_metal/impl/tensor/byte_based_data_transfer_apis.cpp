// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <tt-metalium/experimental/byte_based_tensor_transfers.hpp>

#include "mesh_tensor_impl.hpp"

namespace tt::tt_metal {

namespace {

distributed::MeshCoordinate shard_or_only_device(
    distributed::MeshCommandQueue& queue, const std::optional<distributed::MeshCoordinate>& shard) {
    if (shard.has_value()) {
        return *shard;
    }
    TT_FATAL(
        queue.device()->num_devices() == 1,
        "A byte-based tensor transfer on a mesh of {} devices must name the shard to transfer",
        queue.device()->num_devices());
    return *distributed::MeshCoordinateRange(queue.device()->shape()).begin();
}

}  // namespace

void enqueue_read_tensor(
    distributed::MeshCommandQueue& queue,
    const MeshTensor& device_tensor,
    std::byte* dst,
    const std::optional<BufferRegion>& region,
    bool blocking,
    const std::optional<distributed::MeshCoordinate>& shard) {
    std::vector<distributed::ShardDataTransfer> shard_data_transfers = {
        distributed::ShardDataTransfer{shard_or_only_device(queue, shard)}.host_data(dst).region(region)};
    queue.enqueue_read_shards(shard_data_transfers, device_tensor.impl().raw_mesh_buffer(), blocking);
}

void enqueue_write_tensor(
    distributed::MeshCommandQueue& queue,
    const std::byte* src,
    MeshTensor& device_tensor,
    const std::optional<BufferRegion>& region,
    const std::optional<distributed::MeshCoordinate>& shard) {
    std::vector<distributed::ShardDataTransfer> shard_data_transfers = {
        distributed::ShardDataTransfer{shard_or_only_device(queue, shard)}
            .host_data(const_cast<std::byte*>(src))
            .region(region)};
    queue.enqueue_write_shards(device_tensor.impl().raw_mesh_buffer(), shard_data_transfers, false);
}

}  // namespace tt::tt_metal
