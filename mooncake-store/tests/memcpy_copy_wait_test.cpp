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

// The local copy path enqueues a task's device copies and waits for them
// once at the end. A device copy can still be running when the call that
// enqueued it returns (a HIP device-to-device copy, the DMA of a copy from
// pageable memory), so the task must not be reported done before that wait,
// however it ends. A fake accelerator whose copies only happen when they are
// waited for shows on the CPU whether they were.

#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <vector>

#include <gtest/gtest.h>

#include "device/accelerator_registry.h"
#include "replica.h"
#include "storage_backend.h"
#include "transfer_engine.h"
#include "transfer_task.h"

namespace mooncake {
namespace {

constexpr size_t kPiece = 4096;
constexpr size_t kArena = 16 * kPiece;

// Device memory stands in as a host arena. CopyAsync only records a copy;
// SynchronizeCopies() does the recorded ones, as a device would finish them.
class DeferredCopyDevice final : public device::AcceleratorDevice {
   public:
    device::AcceleratorVendor Vendor() const override {
        return device::AcceleratorVendor::kIntel;
    }
    bool Available(bool) const override { return true; }
    device::PointerInfo QueryPointer(const void* ptr) const override {
        const char* at = static_cast<const char*>(ptr);
        if (at >= arena && at < arena + kArena)
            return {device::MemoryKind::kDevice, 0};
        return {device::MemoryKind::kHost, -1};
    }
    int32_t CurrentDeviceId() const override { return 0; }
    void SetContext(int32_t) const override {}
    bool Copy(void* dst, const void* src, size_t size,
              device::CopyDirection) const override {
        std::memcpy(dst, src, size);
        return true;
    }
    bool CopyAsync(void* dst, const void* src, size_t size,
                   device::CopyDirection) const override {
        if (src == throw_at) throw std::runtime_error("copy refused");
        if (src == fail_at) return false;
        std::lock_guard<std::mutex> lock(mutex_);
        pending_.push_back({dst, src, size});
        return true;
    }
    bool SynchronizeCopies() const override {
        std::lock_guard<std::mutex> lock(mutex_);
        for (const auto& copy : pending_)
            std::memcpy(copy.dst, copy.src, copy.size);
        pending_.clear();
        return true;
    }
    PinnedHostBuffer AllocatePinnedHost(size_t) const override {
        return PinnedHostBuffer();
    }

    size_t pending() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return pending_.size();
    }

    char arena[kArena] = {};
    const void* fail_at = nullptr;
    const void* throw_at = nullptr;

   private:
    struct Pending {
        void* dst;
        const void* src;
        size_t size;
    };
    mutable std::mutex mutex_;
    mutable std::vector<Pending> pending_;
};

DeferredCopyDevice g_device;
const device::AcceleratorDeviceRegistrar g_registrar(g_device);

class MemcpyCopyWaitTest : public ::testing::Test {
   protected:
    void SetUp() override {
        engine_ = std::make_shared<TransferEngine>(false);
        ASSERT_EQ(engine_->init(P2PHANDSHAKE, "127.0.0.1:0"), 0);
        ASSERT_NE(engine_->installTransport("tcp", nullptr), nullptr);
        name_ = engine_->getLocalIpAndPort();
        void* memory = nullptr;
        ASSERT_EQ(posix_memalign(&memory, 4096, kArena), 0);
        segment_ = static_cast<char*>(memory);
        std::memset(segment_, 0, kArena);
        submitter_ =
            std::make_unique<TransferSubmitter>(*engine_, backend_, name_);
        for (size_t i = 0; i < kArena; ++i)
            g_device.arena[i] = static_cast<char>(i * 7 + 3);
        g_device.fail_at = nullptr;
        g_device.throw_at = nullptr;
    }

    void TearDown() override {
        submitter_.reset();
        std::free(segment_);
        engine_.reset();
    }

    // A replica in this client's own segment, which the submitter copies
    // itself.
    Replica::Descriptor ownReplica(size_t size) const {
        MemoryDescriptor memory;
        memory.buffer_descriptor.size_ = size;
        memory.buffer_descriptor.buffer_address_ =
            reinterpret_cast<uint64_t>(segment_);
        memory.buffer_descriptor.protocol_ = "tcp";
        memory.buffer_descriptor.transport_endpoint_ = name_;
        Replica::Descriptor descriptor;
        descriptor.descriptor_variant = memory;
        descriptor.status = ReplicaStatus::COMPLETE;
        return descriptor;
    }

    // Puts three device pieces into the own segment.
    ErrorCode put() {
        std::vector<Slice> slices{{g_device.arena, kPiece},
                                  {g_device.arena + kPiece, kPiece},
                                  {g_device.arena + 2 * kPiece, kPiece}};
        auto future = submitter_->submit(ownReplica(3 * kPiece), slices,
                                         TransferRequest::WRITE);
        if (!future) return ErrorCode::INTERNAL_ERROR;
        EXPECT_EQ(future->strategy(), TransferStrategy::LOCAL_MEMCPY);
        return future->get();
    }

    std::shared_ptr<TransferEngine> engine_;
    std::shared_ptr<StorageBackend> backend_;
    std::unique_ptr<TransferSubmitter> submitter_;
    std::string name_;
    char* segment_ = nullptr;
};

TEST_F(MemcpyCopyWaitTest, TaskIsDoneOnlyAfterItsCopies) {
    ASSERT_EQ(put(), ErrorCode::OK);
    EXPECT_EQ(g_device.pending(), 0u);
    EXPECT_EQ(std::memcmp(segment_, g_device.arena, 3 * kPiece), 0);
}

TEST_F(MemcpyCopyWaitTest, FailedCopyWaitsForTheOnesBefore) {
    g_device.fail_at = g_device.arena + kPiece;
    EXPECT_EQ(put(), ErrorCode::TRANSFER_FAIL);
    // The first piece's copy had been enqueued: it finished before the task
    // was reported, so its memory is free to reuse.
    EXPECT_EQ(g_device.pending(), 0u);
    EXPECT_EQ(std::memcmp(segment_, g_device.arena, kPiece), 0);
}

TEST_F(MemcpyCopyWaitTest, ThrowingCopyWaitsForTheOnesBefore) {
    g_device.throw_at = g_device.arena + kPiece;
    EXPECT_EQ(put(), ErrorCode::TRANSFER_FAIL);
    EXPECT_EQ(g_device.pending(), 0u);
    EXPECT_EQ(std::memcmp(segment_, g_device.arena, kPiece), 0);
}

}  // namespace
}  // namespace mooncake
