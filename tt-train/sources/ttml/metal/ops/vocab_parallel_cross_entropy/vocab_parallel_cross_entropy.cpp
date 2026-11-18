// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "vocab_parallel_cross_entropy.hpp"

#include "device/vocab_parallel_cross_entropy_device_operation.hpp"
#include "ttnn/operations/eltwise/binary/binary.hpp"

namespace ttml::metal {

namespace {
// One upstream value, or one per row, can be folded into the kernel's row scale.
bool can_fuse_upstream(const ttnn::Tensor& logits, const ttnn::Tensor& grad) {
    if (grad.storage_type() != ttnn::StorageType::DEVICE || grad.layout() != ttnn::Layout::TILE ||
        (grad.dtype() != ttnn::DataType::BFLOAT16 && grad.dtype() != ttnn::DataType::FLOAT32) ||
        grad.memory_config() != ttnn::DRAM_MEMORY_CONFIG || grad.device() != logits.device() ||
        grad.tensor_spec().tile() != logits.tensor_spec().tile()) {
        return false;
    }
    if (grad.logical_shape() == ttnn::Shape({1, 1, 1, 1})) {
        return true;
    }
    auto per_row = logits.logical_shape();
    per_row[-1] = 1U;
    return grad.logical_shape() == per_row && grad.padded_shape()[-2] == logits.padded_shape()[-2];
}
}  // namespace

ttnn::Tensor vocab_parallel_ce_stats(
    const ttnn::Tensor& logits, const ttnn::Tensor& target, std::optional<uint32_t> cluster_axis) {
    return ttnn::prim::ttml_vocab_parallel_ce_stats(logits, target, cluster_axis);
}

std::array<ttnn::Tensor, 2> vocab_parallel_ce_combine(const ttnn::Tensor& gathered_stats) {
    auto result = ttnn::prim::ttml_vocab_parallel_ce_combine(gathered_stats);
    return {result[0], result[1]};
}

ttnn::Tensor vocab_parallel_ce_bw(
    const ttnn::Tensor& logits,
    const ttnn::Tensor& target,
    const ttnn::Tensor& state,
    const ttnn::Tensor& upstream,
    float scaler,
    std::optional<uint32_t> cluster_axis) {
    if (can_fuse_upstream(logits, upstream)) {
        return ttnn::prim::ttml_vocab_parallel_ce_bw(logits, target, state, upstream, scaler, cluster_axis);
    }
    return ttnn::multiply(
        ttnn::prim::ttml_vocab_parallel_ce_bw(logits, target, state, std::nullopt, scaler, cluster_axis), upstream);
}

}  // namespace ttml::metal
