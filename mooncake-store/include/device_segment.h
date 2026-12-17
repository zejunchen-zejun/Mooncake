// Copyright(C) 2026 Advanced Micro Devices, Inc. All rights reserved.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>

namespace mooncake {

// A Store client can hold its global segment in the memory of one of its
// GPUs instead of host memory: MC_STORE_SEGMENT_DEVICE=<ordinal>, protocol
// "hip". The memory comes from the hip transport's allocator, which exports
// it through a fabric handle where the device supports one, so GPUs on
// another tray reach the segment over the fabric (UALink) in one hop. The
// device relay leaves such a segment alone: it only carries host memory.
struct DeviceSegmentConfig {
    // Device holding the segment; nullopt keeps it in host memory.
    std::optional<int32_t> device;
    // MC_STORE_SEGMENT_DEVICE is set to something that is not an ordinal.
    bool invalid = false;

    static DeviceSegmentConfig FromEnvironment();
};

// `bytes` of fabric-exportable device memory on `device` (plain device
// memory where the fabric is not available). Nullptr when the build has no
// HIP, the device does not exist or the allocation fails. The caller's
// current device is left as it was.
void* AllocateStoreDeviceSegment(size_t bytes, int32_t device);
void FreeStoreDeviceSegment(void* base);

}  // namespace mooncake
