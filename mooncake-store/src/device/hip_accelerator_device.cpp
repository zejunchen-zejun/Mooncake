#include "device/accelerator_registry.h"
#include "pinned_host_buffer.h"

#include "cuda_alike.h"

#include <cstdlib>
#include <cstring>
#include <unordered_map>
#include <unordered_set>

#if defined(USE_HIP)

namespace mooncake {
namespace device {

void EnsureHipAcceleratorDeviceLinked() {}

namespace {

void FreeHipPinnedHostBuffer(void* addr) { hipHostFree(addr); }

// MC_HIP_COPY_SYNC=1 keeps the blocking hipMemcpy on the legacy null stream.
bool UseLegacySyncCopy() {
    static const bool legacy = [] {
        const char* env = std::getenv("MC_HIP_COPY_SYNC");
        return env != nullptr && std::strcmp(env, "1") == 0;
    }();
    return legacy;
}

// One non-blocking stream per (thread, device). A copy on it neither waits
// for nor holds up work other threads of the process put on the null stream.
// Streams live as long as their thread; none is destroyed at exit, when the
// runtime may already be gone.
hipStream_t ThreadCopyStream(int device_id) {
    thread_local std::unordered_map<int, hipStream_t> streams;
    auto it = streams.find(device_id);
    if (it != streams.end()) return it->second;
    hipStream_t stream = nullptr;
    if (hipStreamCreateWithFlags(&stream, hipStreamNonBlocking) != hipSuccess) {
        hipGetLastError();
        stream = nullptr;
    }
    streams.emplace(device_id, stream);
    return stream;
}

// hipMemcpy, waited for. hipMemcpy can return before the copy has finished:
// a device-to-device copy is asynchronous with respect to the host, and so is
// the DMA of a copy from pageable host memory.
bool BlockingCopy(void* dst, const void* src, size_t size, hipMemcpyKind kind) {
    if (hipMemcpy(dst, src, size, kind) != hipSuccess) {
        hipGetLastError();
        return false;
    }
    if (hipStreamSynchronize(nullptr) != hipSuccess) {
        hipGetLastError();
        return false;
    }
    return true;
}

// The streams this thread enqueued copies on since its last
// SynchronizeCopies().
std::unordered_set<hipStream_t>& PendingCopyStreams() {
    thread_local std::unordered_set<hipStream_t> pending;
    return pending;
}

hipMemcpyKind CopyKind(CopyDirection direction) {
    switch (direction) {
        case CopyDirection::kHostToDevice:
            return hipMemcpyHostToDevice;
        case CopyDirection::kDeviceToHost:
            return hipMemcpyDeviceToHost;
        case CopyDirection::kDeviceToDevice:
            return hipMemcpyDeviceToDevice;
        case CopyDirection::kHostToHost:
        case CopyDirection::kAuto:
            break;
    }
    return hipMemcpyDefault;
}

class HipAcceleratorDevice final : public ProbeCachedAcceleratorDevice {
   public:
    AcceleratorVendor Vendor() const override {
        return AcceleratorVendor::kHip;
    }

    bool ProbeAvailable() const override {
        int count = 0;
        return hipGetDeviceCount(&count) == hipSuccess && count > 0;
    }

    PointerInfo QueryPointer(const void* ptr) const override {
        hipPointerAttribute_t attr{};
        if (hipPointerGetAttributes(&attr, ptr) == hipSuccess &&
            attr.type == hipMemoryTypeDevice) {
            return PointerInfo{.kind = MemoryKind::kDevice,
                               .device_id = attr.device};
        }
        hipGetLastError();
        return PointerInfo{.kind = MemoryKind::kHost, .device_id = -1};
    }

    int32_t CurrentDeviceId() const override {
        int device_id = -1;
        return hipGetDevice(&device_id) == hipSuccess ? device_id : -1;
    }

    void SetContext(int32_t device_id) const override {
        if (device_id >= 0) hipSetDevice(device_id);
    }

    bool Copy(void* dst, const void* src, size_t size,
              CopyDirection direction) const override {
        hipMemcpyKind kind = hipMemcpyDefault;
        switch (direction) {
            case CopyDirection::kHostToDevice:
                kind = hipMemcpyHostToDevice;
                break;
            case CopyDirection::kDeviceToHost:
                kind = hipMemcpyDeviceToHost;
                break;
            case CopyDirection::kDeviceToDevice:
                kind = hipMemcpyDeviceToDevice;
                break;
            case CopyDirection::kHostToHost:
            case CopyDirection::kAuto:
                kind = hipMemcpyDefault;
                break;
        }
        // Callers reuse or hand off the memory as soon as Copy returns (the
        // device relay's staging slots, the local copy path), so every path
        // below returns only once the copy has finished.
        if (UseLegacySyncCopy()) {
            return BlockingCopy(dst, src, size, kind);
        }
        int device_id = -1;
        if (hipGetDevice(&device_id) != hipSuccess) {
            hipGetLastError();
            device_id = -1;
        }
        hipStream_t stream = ThreadCopyStream(device_id);
        if (stream == nullptr) {
            return BlockingCopy(dst, src, size, kind);
        }
        const bool enqueued =
            hipMemcpyAsync(dst, src, size, kind, stream) == hipSuccess;
        if (!enqueued) hipGetLastError();
        // Also after a failed enqueue: nothing of it may still be running.
        if (hipStreamSynchronize(stream) != hipSuccess) {
            hipGetLastError();
            return false;
        }
        return enqueued;
    }

    bool CopyAsync(void* dst, const void* src, size_t size,
                   CopyDirection direction) const override {
        if (UseLegacySyncCopy()) {
            return Copy(dst, src, size, direction);
        }
        int device_id = -1;
        if (hipGetDevice(&device_id) != hipSuccess) {
            hipGetLastError();
            device_id = -1;
        }
        hipStream_t stream = ThreadCopyStream(device_id);
        if (stream == nullptr) {
            return Copy(dst, src, size, direction);
        }
        // Pending before the enqueue: SynchronizeCopies() then also waits for
        // whatever of a failed one may have started.
        PendingCopyStreams().insert(stream);
        if (hipMemcpyAsync(dst, src, size, CopyKind(direction), stream) !=
            hipSuccess) {
            hipGetLastError();
            return false;
        }
        return true;
    }

    bool SynchronizeCopies() const override {
        bool ok = true;
        auto& pending = PendingCopyStreams();
        for (hipStream_t stream : pending) {
            if (hipStreamSynchronize(stream) != hipSuccess) {
                hipGetLastError();
                ok = false;
            }
        }
        pending.clear();
        return ok;
    }

    PinnedHostBuffer AllocatePinnedHost(size_t size) const override {
        void* addr = nullptr;
        if (hipHostMalloc(&addr, size, 0) != hipSuccess) {
            hipGetLastError();
            return PinnedHostBuffer();
        }
        return PinnedHostBuffer(addr, size, FreeHipPinnedHostBuffer);
    }
};

const AcceleratorDevice& HipDeviceInstance() {
    static HipAcceleratorDevice device;
    return device;
}

const AcceleratorDeviceRegistrar registered_hip_device(HipDeviceInstance());

}  // namespace
}  // namespace device
}  // namespace mooncake

#endif
