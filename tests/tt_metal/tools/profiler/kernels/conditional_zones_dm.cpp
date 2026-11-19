// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/debug/kernel_profiler.hpp"

// Four DeviceZoneScopedNIf zones per iteration: a compile-time pair (ZONE_CT_ON / ZONE_CT_OFF are kernel
// defines) and a runtime pair (runtime args 0 and 1). The two inactive ones must leave no marker and take no
// slot of the profiler buffer: LOOP_COUNT is chosen so the two active zones fill most of it, so an inactive
// zone that still took slots would cut the active zones' counts short (test_device_profiler.py).
void kernel_main() {
    constexpr bool ct_on = ZONE_CT_ON != 0;
    constexpr bool ct_off = ZONE_CT_OFF != 0;
    const bool rt_on = get_arg_val<uint32_t>(0) != 0;
    const bool rt_off = get_arg_val<uint32_t>(1) != 0;
    for (int i = 0; i < LOOP_COUNT; i++) {
        {
            DeviceZoneScopedNIf("TEST-CT-ON", ct_on);
            for (int j = 0; j < LOOP_SIZE; j++) {
                asm volatile("nop");
            }
        }
        {
            DeviceZoneScopedNIf("TEST-CT-OFF", ct_off);
            for (int j = 0; j < LOOP_SIZE; j++) {
                asm volatile("nop");
            }
        }
        {
            DeviceZoneScopedNIf("TEST-RT-ON", rt_on);
            for (int j = 0; j < LOOP_SIZE; j++) {
                asm volatile("nop");
            }
        }
        {
            DeviceZoneScopedNIf("TEST-RT-OFF", rt_off);
            for (int j = 0; j < LOOP_SIZE; j++) {
                asm volatile("nop");
            }
        }
    }
}
