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

#include "device_segment.h"

#include <string>

#include <glog/logging.h>

#include "ascii_string.h"
#include "device/accelerator_registry.h"
#include "environ.h"
#include "environment_variables.h"
#include "integer_parser.h"

#if defined(USE_HIP)
#include "transport/hip_transport/hip_transport.h"
#endif

namespace mooncake {

DeviceSegmentConfig DeviceSegmentConfig::FromEnvironment() {
    DeviceSegmentConfig config;
    const std::string text = Environ::ReadOr(
        DeviceSegmentEnvironmentVariables::MC_STORE_SEGMENT_DEVICE,
        std::string());
    if (TrimAsciiWhitespace(text).empty()) return config;
    const auto device =
        TryParseInteger<int32_t>(text, {.trim_ascii_whitespace = true});
    if (!device || *device < 0) {
        config.invalid = true;
        return config;
    }
    config.device = *device;
    return config;
}

void* AllocateStoreDeviceSegment(size_t bytes, int32_t device_id) {
#if defined(USE_HIP)
    const auto* device = device::GetAcceleratorRegistry().GetDevice(
        device::AcceleratorVendor::kHip);
    int count = 0;
    if (bytes == 0 || !device || !device->Available(true) ||
        hipGetDeviceCount(&count) != hipSuccess || device_id < 0 ||
        device_id >= count) {
        LOG(ERROR) << "No device " << device_id << " for a " << bytes
                   << "-byte Store segment (" << count << " visible)";
        return nullptr;
    }
    const int32_t previous = device->CurrentDeviceId();
    device->SetContext(device_id);
    void* base = HipTransport::allocatePinnedLocalMemory(bytes);
    if (previous >= 0) device->SetContext(previous);
    if (!base) {
        LOG(ERROR) << "Cannot allocate a " << bytes
                   << "-byte Store segment on device " << device_id;
    }
    return base;
#else
    LOG(ERROR) << "A Store segment in device memory needs a HIP build ("
               << bytes << " bytes on device " << device_id << ")";
    return nullptr;
#endif
}

void FreeStoreDeviceSegment(void* base) {
#if defined(USE_HIP)
    if (base) HipTransport::freePinnedLocalMemory(base);
#else
    (void)base;
#endif
}

}  // namespace mooncake
