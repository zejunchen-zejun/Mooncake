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

#include "device_relay.h"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <thread>

#include <gtest/gtest.h>

#include "config/device_relay_config.h"
#include "device_segment.h"
#include "replica.h"
#include "storage_backend.h"

namespace mooncake::store {
namespace {

constexpr size_t kSlot = 64 << 10;
constexpr size_t kStaging = 4 * kSlot;
constexpr size_t kRegion = 1 << 20;

// Host memory as staging, with gates a copy out of a slot (the owner's copy
// to host memory, a requester's read) and a copy into a slot can be held at:
// a held copy is one still running.
class GatedStaging final : public DeviceRelayStaging {
   public:
    explicit GatedStaging(int32_t device_id = 0)
        : memory_(MakeHostRelayStaging(kStaging, device_id)) {}
    int32_t deviceId() const override { return memory_->deviceId(); }
    void* base() const override { return memory_->base(); }
    size_t size() const override { return memory_->size(); }
    bool copyIn(void* staging, const void* local, size_t length) override {
        if (isDeviceMemory(local)) ++device_copies;
        {
            std::unique_lock<std::mutex> lock(mutex_);
            ++arrived_in_;
            cv_.notify_all();
            cv_.wait(lock, [this] { return !closed_in_; });
        }
        return !fail_copies && memory_->copyIn(staging, local, length);
    }
    bool copyOut(void* local, const void* staging, size_t length) override {
        if (isDeviceMemory(local)) ++device_copies;
        {
            std::unique_lock<std::mutex> lock(mutex_);
            ++arrived_;
            cv_.notify_all();
            cv_.wait(lock, [this] { return !closed_; });
        }
        return !fail_copies && memory_->copyOut(local, staging, length);
    }
    bool isHostMemory(const void* address) const override {
        const char* begin = static_cast<const char*>(device_address);
        const char* at = static_cast<const char*>(address);
        return !begin || at < begin || at >= begin + device_length;
    }
    bool isDeviceMemory(const void* address) const override {
        return !isHostMemory(address);
    }
    int32_t deviceOf(const void* address) const override {
        return isHostMemory(address) ? -1 : device_of_buffer;
    }

    void close() {
        std::lock_guard<std::mutex> lock(mutex_);
        closed_ = true;
    }
    void open() {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            closed_ = false;
            closed_in_ = false;
        }
        cv_.notify_all();
    }
    void waitForCopy() {
        std::unique_lock<std::mutex> lock(mutex_);
        cv_.wait(lock, [this] { return arrived_ > 0; });
    }
    void closeIn() {
        std::lock_guard<std::mutex> lock(mutex_);
        closed_in_ = true;
    }
    void waitForCopyIn() {
        std::unique_lock<std::mutex> lock(mutex_);
        cv_.wait(lock, [this] { return arrived_in_ > 0; });
    }

    std::atomic<bool> fail_copies{false};
    // [device_address, device_address + device_length) is device memory of
    // device `device_of_buffer`.
    const void* device_address = nullptr;
    size_t device_length = 1;
    int32_t device_of_buffer = 0;
    std::atomic<int> device_copies{0};

   private:
    std::unique_ptr<DeviceRelayStaging> memory_;
    std::mutex mutex_;
    std::condition_variable cv_;
    bool closed_ = false;
    bool closed_in_ = false;
    size_t arrived_ = 0;
    size_t arrived_in_ = 0;
};

struct Node {
    std::shared_ptr<TransferEngine> engine;
    std::string name;
    // The staging of the first device.
    GatedStaging* staging = nullptr;
    std::shared_ptr<DeviceRelay> relay;
    // What a mounted host segment would be.
    char* region = nullptr;

    void start(DeviceRelayOptions options, int devices = 1) {
        engine = std::make_shared<TransferEngine>(false);
        ASSERT_EQ(engine->init(P2PHANDSHAKE, "127.0.0.1:0"), 0);
        ASSERT_NE(engine->installTransport("tcp", nullptr), nullptr);
        name = engine->getLocalIpAndPort();
        void* memory = nullptr;
        ASSERT_EQ(posix_memalign(&memory, 4096, kRegion), 0);
        region = static_cast<char*>(memory);
        std::memset(region, 0, kRegion);
        ASSERT_EQ(engine->registerLocalMemory(region, kRegion), 0);

        std::vector<std::unique_ptr<DeviceRelayStaging>> stagings;
        for (int device = 0; device < devices; ++device) {
            auto gated = std::make_unique<GatedStaging>(device);
            if (device == 0) staging = gated.get();
            stagings.push_back(std::move(gated));
        }
        relay = std::make_shared<DeviceRelay>(engine, std::move(stagings),
                                              options, name);
        ASSERT_TRUE(relay->start("127.0.0.1", "127.0.0.1"));
        relay->addRegion(region, kRegion);
    }

    void stop() {
        if (relay) relay->stop();
        relay.reset();
        if (engine && region) engine->unregisterLocalMemory(region);
        std::free(region);
        region = nullptr;
        engine.reset();
    }
};

class DeviceRelayTest : public ::testing::Test {
   protected:
    Node requester, owner;
    std::atomic<int> fallbacks{0};

    void start(DeviceRelayOptions options = {}, int devices = 1,
               size_t slot_bytes = kSlot) {
        options.slot_bytes = slot_bytes;
        options.same_host = true;
        requester.start(options, devices);
        owner.start(options, devices);
        if (HasFatalFailure()) return;
        // TCP buffer descriptors carry no relay address, so say who is who.
        connect(requester, owner);
        connect(owner, requester);
    }

    static void connect(Node& from, Node& to) {
        from.relay->setPeerResolver(
            [name = to.name, endpoint = to.relay->endpoint()](
                const std::string& peer) -> std::optional<DeviceRelay::Peer> {
                if (peer != name) return std::nullopt;
                return DeviceRelay::Peer{endpoint, {}};
            });
    }

    void TearDown() override {
        if (requester.staging) requester.staging->open();
        if (owner.staging) owner.staging->open();
        requester.stop();
        owner.stop();
    }

    static std::vector<char> pattern(size_t size, unsigned seed) {
        std::vector<char> data(size);
        for (size_t i = 0; i < size; ++i)
            data[i] = static_cast<char>((i * 31 + i / 253 + seed) % 251);
        return data;
    }

    uint64_t remote(size_t offset) const {
        return reinterpret_cast<uint64_t>(owner.region) + offset;
    }

    DeviceRelay::Fallback countingFallback(ErrorCode result = ErrorCode::OK) {
        return [this, result] {
            ++fallbacks;
            return result;
        };
    }

    ErrorCode run(std::vector<DeviceRelayTransfer> transfers,
                  TransferRequest::OpCode opcode,
                  ErrorCode fallback_result = ErrorCode::OK) {
        auto state = requester.relay->submit(std::move(transfers), opcode,
                                             countingFallback(fallback_result));
        if (!state) return ErrorCode::INTERNAL_ERROR;
        TransferFuture future(state);
        EXPECT_EQ(future.strategy(), TransferStrategy::DEVICE_RELAY);
        return future.get();
    }
};

TEST_F(DeviceRelayTest, WritesAndReadsThroughSeveralRounds) {
    start();
    // Five slots' worth, off the slot grid at both ends.
    const size_t size = 5 * kSlot - 1234;
    auto data = pattern(size, 7);
    ASSERT_EQ(run({{owner.name, data.data(), remote(4097), size}},
                  TransferRequest::WRITE),
              ErrorCode::OK);
    EXPECT_EQ(std::memcmp(owner.region + 4097, data.data(), size), 0);
    EXPECT_EQ(owner.region[4096], 0);
    EXPECT_EQ(owner.region[4097 + size], 0);

    std::vector<char> back(size + 2, 0x5a);
    ASSERT_EQ(run({{owner.name, back.data() + 1, remote(4097), size}},
                  TransferRequest::READ),
              ErrorCode::OK);
    EXPECT_EQ(std::memcmp(back.data() + 1, data.data(), size), 0);
    EXPECT_EQ(back.front(), 0x5a);
    EXPECT_EQ(back.back(), 0x5a);

    EXPECT_EQ(fallbacks, 0);
    const auto sent = requester.relay->stats();
    EXPECT_EQ(sent.relayed_ops, 2u);
    EXPECT_EQ(sent.relayed_bytes, 2 * size);
    EXPECT_EQ(sent.retired_slots, 0u);
    const auto served = owner.relay->stats();
    EXPECT_EQ(served.served_requests, 10u);
    EXPECT_EQ(served.served_bytes, 2 * size);
    EXPECT_EQ(served.rejected_requests, 0u);
}

TEST_F(DeviceRelayTest, PacksScatteredPiecesIntoOneRound) {
    start();
    auto a = pattern(1000, 1), b = pattern(3, 2), c = pattern(kSlot, 3);
    ASSERT_EQ(run({{owner.name, a.data(), remote(0), a.size()},
                   {owner.name, b.data(), remote(70000), b.size()},
                   {owner.name, c.data(), remote(200000), c.size()}},
                  TransferRequest::WRITE),
              ErrorCode::OK);
    EXPECT_EQ(std::memcmp(owner.region, a.data(), a.size()), 0);
    EXPECT_EQ(std::memcmp(owner.region + 70000, b.data(), b.size()), 0);
    EXPECT_EQ(std::memcmp(owner.region + 200000, c.data(), c.size()), 0);
    // 1000 + 3 + most of c in the first round, the rest of c in a second.
    EXPECT_EQ(owner.relay->stats().served_requests, 2u);

    std::vector<char> a2(a.size()), b2(b.size()), c2(c.size());
    ASSERT_EQ(run({{owner.name, a2.data(), remote(0), a2.size()},
                   {owner.name, b2.data(), remote(70000), b2.size()},
                   {owner.name, c2.data(), remote(200000), c2.size()}},
                  TransferRequest::READ),
              ErrorCode::OK);
    EXPECT_EQ(a2, a);
    EXPECT_EQ(b2, b);
    EXPECT_EQ(c2, c);
}

TEST_F(DeviceRelayTest, RunsBothDirectionsAtOnce) {
    start();
    constexpr int kThreads = 6;
    constexpr size_t kSize = 3 * kSlot + 17;
    std::vector<std::thread> threads;
    std::atomic<int> failures{0};
    for (int t = 0; t < kThreads; ++t) {
        threads.emplace_back([&, t] {
            // Even threads go requester -> owner, odd ones the other way.
            Node& from = t % 2 ? owner : requester;
            Node& to = t % 2 ? requester : owner;
            const size_t offset = (t / 2) * (kRegion / 4);
            const uint64_t address =
                reinterpret_cast<uint64_t>(to.region) + offset;
            for (int round = 0; round < 8; ++round) {
                auto data = pattern(kSize, t * 100 + round);
                std::vector<char> back(kSize);
                auto write =
                    from.relay->submit({{to.name, data.data(), address, kSize}},
                                       TransferRequest::WRITE, nullptr);
                if (!write || TransferFuture(write).get() != ErrorCode::OK) {
                    ++failures;
                    continue;
                }
                auto read =
                    from.relay->submit({{to.name, back.data(), address, kSize}},
                                       TransferRequest::READ, nullptr);
                if (!read || TransferFuture(read).get() != ErrorCode::OK ||
                    back != data)
                    ++failures;
            }
        });
    }
    for (auto& thread : threads) thread.join();
    EXPECT_EQ(failures, 0);
    EXPECT_EQ(requester.relay->stats().relayed_ops, 48u);
    EXPECT_EQ(owner.relay->stats().relayed_ops, 48u);
}

TEST_F(DeviceRelayTest, OwnerOnlyServesItsRegions) {
    start();
    auto data = pattern(4096, 9);
    // One byte past the region.
    EXPECT_EQ(run({{owner.name, data.data(), remote(kRegion - 4095), 4096}},
                  TransferRequest::WRITE),
              ErrorCode::OK);
    EXPECT_EQ(fallbacks, 1);
    EXPECT_EQ(owner.relay->stats().rejected_requests, 1u);
    EXPECT_EQ(requester.relay->stats().fallback_ops, 1u);
    EXPECT_EQ(requester.relay->stats().relayed_ops, 0u);
    // The peer is left alone for a while after that.
    EXPECT_FALSE(requester.relay->eligible(owner.name, remote(0), 4096,
                                           {{data.data(), 4096}}));
}

TEST_F(DeviceRelayTest, RemovedRegionIsNoLongerServed) {
    start();
    auto data = pattern(4096, 4);
    ASSERT_EQ(run({{owner.name, data.data(), remote(0), 4096}},
                  TransferRequest::WRITE),
              ErrorCode::OK);
    EXPECT_EQ(fallbacks, 0);
    owner.relay->removeRegion(owner.region);
    std::vector<char> back(4096, 1);
    // What the fallback returns is what the caller gets.
    EXPECT_EQ(run({{owner.name, back.data(), remote(0), 4096}},
                  TransferRequest::READ, ErrorCode::TRANSFER_FAIL),
              ErrorCode::TRANSFER_FAIL);
    EXPECT_EQ(fallbacks, 1);
    EXPECT_EQ(back, std::vector<char>(4096, 1));
}

TEST_F(DeviceRelayTest, FailedStagingCopyFallsBack) {
    start();
    auto data = pattern(4096, 5);
    requester.staging->fail_copies = true;
    EXPECT_EQ(run({{owner.name, data.data(), remote(0), 4096}},
                  TransferRequest::WRITE),
              ErrorCode::OK);
    EXPECT_EQ(fallbacks, 1);
    EXPECT_EQ(owner.relay->stats().served_requests, 0u);
    EXPECT_EQ(requester.relay->stats().retired_slots, 0u);
}

TEST_F(DeviceRelayTest, Eligibility) {
    DeviceRelayOptions options;
    options.min_bytes = 1024;
    // Device memory is carried by default; here it is not.
    options.device_source = false;
    start(options);
    std::vector<char> data(4096);
    const std::vector<Slice> slices{{data.data(), data.size()}};
    EXPECT_TRUE(requester.relay->eligible(owner.name, remote(0), 4096, slices));
    // Below the threshold, to this process, to a peer without a relay.
    EXPECT_FALSE(
        requester.relay->eligible(owner.name, remote(0), 1023, slices));
    EXPECT_FALSE(
        requester.relay->eligible(requester.name, remote(0), 4096, slices));
    EXPECT_FALSE(
        requester.relay->eligible("127.0.0.1:1", remote(0), 4096, slices));
    EXPECT_FALSE(requester.relay->eligible("", remote(0), 4096, slices));
    // A local buffer that is device memory already.
    requester.staging->device_address = data.data();
    EXPECT_FALSE(
        requester.relay->eligible(owner.name, remote(0), 4096, slices));
    requester.staging->device_address = nullptr;

    // A target inside a device buffer of the peer goes there directly.
    requester.relay->setPeerResolver(
        [this](const std::string&) -> std::optional<DeviceRelay::Peer> {
            return DeviceRelay::Peer{owner.relay->endpoint(),
                                     {{remote(8192), 4096}}};
        });
    EXPECT_TRUE(requester.relay->eligible(owner.name, remote(0), 8192, slices));
    EXPECT_FALSE(
        requester.relay->eligible(owner.name, remote(0), 8193, slices));
    EXPECT_FALSE(
        requester.relay->eligible(owner.name, remote(12287), 2048, slices));
    EXPECT_TRUE(
        requester.relay->eligible(owner.name, remote(12288), 2048, slices));
}

TEST_F(DeviceRelayTest, SameHostPeersNeedTheOption) {
    DeviceRelayOptions options;
    options.slot_bytes = kSlot;
    requester.start(options);
    owner.start(options);
    ASSERT_FALSE(HasFatalFailure());
    connect(requester, owner);
    std::vector<char> data(4096);
    EXPECT_FALSE(requester.relay->eligible(owner.name, remote(0), 4096,
                                           {{data.data(), data.size()}}));
}

TEST_F(DeviceRelayTest, LostReplyIsFencedBeforeFallingBack) {
    DeviceRelayOptions options;
    options.rpc_timeout = std::chrono::milliseconds(200);
    start(options);
    auto data = pattern(4096, 6);
    owner.staging->close();
    auto state =
        requester.relay->submit({{owner.name, data.data(), remote(0), 4096}},
                                TransferRequest::WRITE, countingFallback());
    ASSERT_TRUE(state);
    TransferFuture future(state);
    owner.staging->waitForCopy();
    // The reply times out while the owner still holds the request; the fence
    // waits for it.
    std::this_thread::sleep_for(std::chrono::milliseconds(400));
    EXPECT_FALSE(future.isReady());
    EXPECT_EQ(fallbacks, 0);
    owner.staging->open();
    EXPECT_EQ(future.get(), ErrorCode::OK);
    EXPECT_EQ(fallbacks, 1);
    const auto stats = requester.relay->stats();
    EXPECT_EQ(stats.fallback_ops, 1u);
    EXPECT_EQ(stats.retired_slots, 0u);
    EXPECT_EQ(std::memcmp(owner.region, data.data(), 4096), 0);
}

TEST_F(DeviceRelayTest, UnfencedRequestRetiresItsSlot) {
    DeviceRelayOptions options;
    options.rpc_timeout = std::chrono::milliseconds(100);
    start(options);
    auto data = pattern(4096, 8);
    owner.staging->close();
    // The owner never lets go, so neither the request nor its fence returns.
    EXPECT_EQ(run({{owner.name, data.data(), remote(0), 4096}},
                  TransferRequest::WRITE),
              ErrorCode::TRANSFER_FAIL);
    EXPECT_EQ(fallbacks, 0);
    const auto stats = requester.relay->stats();
    EXPECT_EQ(stats.failed_ops, 1u);
    EXPECT_EQ(stats.retired_slots, 1u);
    owner.staging->open();
}

TEST_F(DeviceRelayTest, StoppedRelayTakesNothing) {
    start();
    std::vector<char> data(4096);
    requester.relay->stop();
    EXPECT_FALSE(requester.relay->eligible(owner.name, remote(0), 4096,
                                           {{data.data(), data.size()}}));
    EXPECT_EQ(
        requester.relay->submit({{owner.name, data.data(), remote(0), 4096}},
                                TransferRequest::WRITE, nullptr),
        nullptr);
}

TEST_F(DeviceRelayTest, NeedsTwoSlots) {
    auto engine = std::make_shared<TransferEngine>(false);
    ASSERT_EQ(engine->init(P2PHANDSHAKE, "127.0.0.1:0"), 0);
    ASSERT_NE(engine->installTransport("tcp", nullptr), nullptr);
    DeviceRelayOptions options;
    options.slot_bytes = kSlot;
    // The second device holds one slot, which cannot serve both roles.
    std::vector<std::unique_ptr<DeviceRelayStaging>> stagings;
    stagings.push_back(MakeHostRelayStaging(kStaging, 0));
    stagings.push_back(MakeHostRelayStaging(kSlot, 1));
    DeviceRelay relay(engine, std::move(stagings), options,
                      engine->getLocalIpAndPort());
    EXPECT_FALSE(relay.start("127.0.0.1", "127.0.0.1"));

    DeviceRelay none(engine, {}, options, engine->getLocalIpAndPort());
    EXPECT_FALSE(none.start("127.0.0.1", "127.0.0.1"));
}

// Bytes staged on each device, in device order.
std::vector<uint64_t> deviceBytes(const DeviceRelay& relay) {
    std::vector<uint64_t> bytes;
    const auto stats = relay.stats();
    for (size_t i = 0; i < stats.devices.size(); ++i) {
        EXPECT_EQ(stats.devices[i].device_id, static_cast<int32_t>(i));
        bytes.push_back(stats.devices[i].bytes);
    }
    return bytes;
}

TEST_F(DeviceRelayTest, RoundsTakeTheDevicesInTurn) {
    start({}, 3);
    // One transfer of six rounds: two on each device, at both ends.
    auto data = pattern(6 * kSlot, 12);
    ASSERT_EQ(run({{owner.name, data.data(), remote(0), data.size()}},
                  TransferRequest::WRITE),
              ErrorCode::OK);
    EXPECT_EQ(std::memcmp(owner.region, data.data(), data.size()), 0);
    const std::vector<uint64_t> even(3, 2 * kSlot);
    EXPECT_EQ(deviceBytes(*requester.relay), even);
    EXPECT_EQ(deviceBytes(*owner.relay), even);

    // Separate transfers go on from where the last one stopped.
    std::vector<char> back(3 * 100);
    for (int i = 0; i < 3; ++i) {
        ASSERT_EQ(
            run({{owner.name, back.data() + i * 100, remote(i * 100), 100}},
                TransferRequest::READ),
            ErrorCode::OK);
    }
    EXPECT_EQ(std::memcmp(back.data(), data.data(), back.size()), 0);
    const std::vector<uint64_t> after(3, 2 * kSlot + 100);
    EXPECT_EQ(deviceBytes(*requester.relay), after);
    EXPECT_EQ(deviceBytes(*owner.relay), after);
    EXPECT_EQ(fallbacks, 0);
}

TEST_F(DeviceRelayTest, BusyDeviceIsPassedOver) {
    // One slot for each role on each of two devices.
    constexpr size_t kBig = kStaging / 2;
    start({}, 2, kBig);
    // A write the owner does not finish keeps the slots of device 0 at both
    // ends.
    auto data = pattern(4096, 13);
    owner.staging->close();
    auto held =
        requester.relay->submit({{owner.name, data.data(), remote(0), 4096}},
                                TransferRequest::WRITE, countingFallback());
    ASSERT_TRUE(held);
    owner.staging->waitForCopy();

    // Meanwhile every round goes over device 1 instead of waiting.
    std::vector<char> back(4 * kBig);
    ASSERT_EQ(run({{owner.name, back.data(), remote(4096), back.size()}},
                  TransferRequest::READ),
              ErrorCode::OK);
    const std::vector<uint64_t> busy{0, 4 * kBig};
    EXPECT_EQ(deviceBytes(*requester.relay), busy);
    EXPECT_EQ(deviceBytes(*owner.relay), busy);

    owner.staging->open();
    EXPECT_EQ(TransferFuture(held).get(), ErrorCode::OK);
    const std::vector<uint64_t> freed{4096, 4 * kBig};
    EXPECT_EQ(deviceBytes(*requester.relay), freed);
    EXPECT_EQ(deviceBytes(*owner.relay), freed);
    EXPECT_EQ(std::memcmp(owner.region, data.data(), 4096), 0);
    EXPECT_EQ(fallbacks, 0);
}

// device_source is on by default.
TEST_F(DeviceRelayTest, DeviceMemoryIsRelayed) {
    start();
    const size_t size = 3 * kSlot + 99;
    auto data = pattern(size, 41);
    requester.staging->device_address = data.data();
    requester.staging->device_length = size;
    EXPECT_TRUE(requester.relay->eligible(owner.name, remote(0), size,
                                          {{data.data(), size}}));
    ASSERT_EQ(run({{owner.name, data.data(), remote(0), size}},
                  TransferRequest::WRITE),
              ErrorCode::OK);
    EXPECT_EQ(std::memcmp(owner.region, data.data(), size), 0);

    std::vector<char> back(size + 2, 0x5a);
    requester.staging->device_address = back.data() + 1;
    requester.staging->device_length = size;
    ASSERT_EQ(run({{owner.name, back.data() + 1, remote(0), size}},
                  TransferRequest::READ),
              ErrorCode::OK);
    EXPECT_EQ(std::memcmp(back.data() + 1, data.data(), size), 0);
    EXPECT_EQ(back.front(), 0x5a);
    EXPECT_EQ(back.back(), 0x5a);
    // Four rounds each way, each copied on the device at this end; the owner
    // copies to and from host memory as ever.
    EXPECT_EQ(requester.staging->device_copies, 8);
    EXPECT_EQ(owner.staging->device_copies, 0);
    const auto stats = requester.relay->stats();
    EXPECT_EQ(stats.relayed_ops, 2u);
    EXPECT_EQ(stats.relayed_bytes, 2 * size);
    EXPECT_EQ(stats.device_source_ops, 2u);
    EXPECT_EQ(owner.relay->stats().served_requests, 8u);
    EXPECT_EQ(fallbacks, 0);

    // Host and device buffers in one operation: each piece is copied its way.
    requester.staging->device_copies = 0;
    auto host = pattern(1000, 42);
    requester.staging->device_address = data.data();
    requester.staging->device_length = size;
    ASSERT_EQ(run({{owner.name, host.data(), remote(0), host.size()},
                   {owner.name, data.data(), remote(8192), 2000}},
                  TransferRequest::WRITE),
              ErrorCode::OK);
    EXPECT_EQ(std::memcmp(owner.region, host.data(), host.size()), 0);
    EXPECT_EQ(std::memcmp(owner.region + 8192, data.data(), 2000), 0);
    EXPECT_EQ(requester.staging->device_copies, 1);
    EXPECT_EQ(requester.relay->stats().device_source_ops, 3u);
}

TEST_F(DeviceRelayTest, DeviceBufferTakesASlotOnItsDevice) {
    start({}, 3);
    // A buffer on device 2: every round stages there at this end.
    auto data = pattern(6 * kSlot, 43);
    requester.staging->device_address = data.data();
    requester.staging->device_length = data.size();
    requester.staging->device_of_buffer = 2;
    ASSERT_EQ(run({{owner.name, data.data(), remote(0), data.size()}},
                  TransferRequest::WRITE),
              ErrorCode::OK);
    EXPECT_EQ(std::memcmp(owner.region, data.data(), data.size()), 0);
    EXPECT_EQ(deviceBytes(*requester.relay),
              (std::vector<uint64_t>{0, 0, 6 * kSlot}));
    // The owner's side takes its devices in turn as ever.
    EXPECT_EQ(deviceBytes(*owner.relay), std::vector<uint64_t>(3, 2 * kSlot));

    // A host buffer goes on with the turn where it was.
    auto host = pattern(kSlot, 44);
    ASSERT_EQ(run({{owner.name, host.data(), remote(6 * kSlot), host.size()}},
                  TransferRequest::WRITE),
              ErrorCode::OK);
    EXPECT_EQ(deviceBytes(*requester.relay),
              (std::vector<uint64_t>{kSlot, 0, 6 * kSlot}));
    EXPECT_EQ(requester.relay->stats().device_source_ops, 1u);
    EXPECT_EQ(fallbacks, 0);
}

TEST_F(DeviceRelayTest, BusyBufferDeviceFallsBackToTheTurn) {
    // One slot for each role on each of two devices.
    constexpr size_t kBig = kStaging / 2;
    start({}, 2, kBig);
    // Device memory of device 1: a buffer to write from, one to read into.
    std::vector<char> device_memory(4096 + 2 * kBig);
    auto data = pattern(4096, 45);
    std::memcpy(device_memory.data(), data.data(), data.size());
    requester.staging->device_address = device_memory.data();
    requester.staging->device_length = device_memory.size();
    requester.staging->device_of_buffer = 1;
    auto stored = pattern(2 * kBig, 46);
    std::memcpy(owner.region + 4096, stored.data(), stored.size());

    // A write the owner does not finish holds the slot of device 1 here and
    // that of device 0 at the owner.
    owner.staging->close();
    auto held = requester.relay->submit(
        {{owner.name, device_memory.data(), remote(0), 4096}},
        TransferRequest::WRITE, countingFallback());
    ASSERT_TRUE(held);
    owner.staging->waitForCopy();

    // The next buffer on device 1 stages on device 0 rather than waiting.
    char* back = device_memory.data() + 4096;
    ASSERT_EQ(run({{owner.name, back, remote(4096), 2 * kBig}},
                  TransferRequest::READ),
              ErrorCode::OK);
    EXPECT_EQ(std::memcmp(back, stored.data(), stored.size()), 0);
    EXPECT_EQ(deviceBytes(*requester.relay),
              (std::vector<uint64_t>{2 * kBig, 0}));
    EXPECT_EQ(deviceBytes(*owner.relay), (std::vector<uint64_t>{0, 2 * kBig}));

    owner.staging->open();
    EXPECT_EQ(TransferFuture(held).get(), ErrorCode::OK);
    EXPECT_EQ(std::memcmp(owner.region, data.data(), data.size()), 0);
    EXPECT_EQ(deviceBytes(*requester.relay),
              (std::vector<uint64_t>{2 * kBig, 4096}));
    EXPECT_EQ(requester.relay->stats().device_source_ops, 2u);
    EXPECT_EQ(fallbacks, 0);
}

// A slot goes to the peer, or to the next transfer, only once the copy into
// or out of it has finished: a copy still running when the slot moved on is
// how a relayed put sends old bytes, or a relayed get has its slot
// overwritten under it. The gates hold a copy as if it were still running.
TEST_F(DeviceRelayTest, SlotMovesOnOnlyAfterItsCopy) {
    // One slot for each role, on one device.
    constexpr size_t kBig = kStaging / 2;
    start({}, 1, kBig);
    auto first = pattern(4096, 71), second = pattern(4096, 72);

    // A put whose copy into the slot is still running: the owner has not
    // been asked, and a second put waits for the slot.
    requester.staging->closeIn();
    auto put = requester.relay->submit(
        {{owner.name, first.data(), remote(0), first.size()}},
        TransferRequest::WRITE, countingFallback());
    ASSERT_TRUE(put);
    requester.staging->waitForCopyIn();
    auto next = requester.relay->submit(
        {{owner.name, second.data(), remote(8192), second.size()}},
        TransferRequest::WRITE, countingFallback());
    ASSERT_TRUE(next);
    std::this_thread::sleep_for(std::chrono::milliseconds(200));
    EXPECT_EQ(owner.relay->stats().served_requests, 0u);
    EXPECT_FALSE(TransferFuture(put).isReady());
    EXPECT_FALSE(TransferFuture(next).isReady());
    requester.staging->open();
    ASSERT_EQ(TransferFuture(put).get(), ErrorCode::OK);
    ASSERT_EQ(TransferFuture(next).get(), ErrorCode::OK);
    EXPECT_EQ(std::memcmp(owner.region, first.data(), first.size()), 0);
    EXPECT_EQ(std::memcmp(owner.region + 8192, second.data(), second.size()),
              0);

    // A get whose copy out of the slot is still running: a put waiting for
    // the slot does not overwrite it, so the get reads what it asked for.
    std::vector<char> back(first.size());
    auto third = pattern(4096, 73);
    requester.staging->close();
    auto get = requester.relay->submit(
        {{owner.name, back.data(), remote(0), back.size()}},
        TransferRequest::READ, countingFallback());
    ASSERT_TRUE(get);
    requester.staging->waitForCopy();
    auto overwrite = requester.relay->submit(
        {{owner.name, third.data(), remote(16384), third.size()}},
        TransferRequest::WRITE, countingFallback());
    ASSERT_TRUE(overwrite);
    std::this_thread::sleep_for(std::chrono::milliseconds(200));
    EXPECT_EQ(owner.relay->stats().served_requests, 3u);
    EXPECT_FALSE(TransferFuture(get).isReady());
    requester.staging->open();
    ASSERT_EQ(TransferFuture(get).get(), ErrorCode::OK);
    ASSERT_EQ(TransferFuture(overwrite).get(), ErrorCode::OK);
    EXPECT_EQ(back, first);
    EXPECT_EQ(std::memcmp(owner.region + 16384, third.data(), third.size()), 0);
    EXPECT_EQ(fallbacks, 0);
}

// Host staging finds a peer's relay in the options: a host buffer names
// none in the segment descriptors.
TEST_F(DeviceRelayTest, HostStagingFindsPeersInTheOptions) {
    DeviceRelayOptions options;
    options.slot_bytes = kSlot;
    options.same_host = true;
    options.host_staging = true;
    owner.start(options);
    ASSERT_FALSE(HasFatalFailure());
    // Without an entry the peer is not relayed to.
    {
        Node stranger;
        stranger.start(options);
        ASSERT_FALSE(HasFatalFailure());
        std::vector<char> probe(4096);
        EXPECT_FALSE(stranger.relay->eligible(owner.name, remote(0), 4096,
                                              {{probe.data(), probe.size()}}));
        stranger.stop();
    }
    options.peers = {{owner.name, owner.relay->endpoint()}};
    requester.start(options);
    ASSERT_FALSE(HasFatalFailure());

    const size_t size = 2 * kSlot + 5;
    auto data = pattern(size, 47);
    ASSERT_EQ(run({{owner.name, data.data(), remote(100), size}},
                  TransferRequest::WRITE),
              ErrorCode::OK);
    EXPECT_EQ(std::memcmp(owner.region + 100, data.data(), size), 0);
    std::vector<char> back(size);
    ASSERT_EQ(run({{owner.name, back.data(), remote(100), size}},
                  TransferRequest::READ),
              ErrorCode::OK);
    EXPECT_EQ(back, data);
    EXPECT_EQ(fallbacks, 0);
    EXPECT_EQ(owner.relay->stats().served_requests, 6u);
}

TEST_F(DeviceRelayTest, StrictRelayFailsInsteadOfFallingBack) {
    DeviceRelayOptions options;
    options.strict = true;
    start(options);
    auto data = pattern(4096, 61);
    // The owner refuses: there is no fallback to run.
    owner.relay->removeRegion(owner.region);
    EXPECT_EQ(run({{owner.name, data.data(), remote(0), 4096}},
                  TransferRequest::WRITE),
              ErrorCode::UNAVAILABLE_IN_CURRENT_MODE);
    EXPECT_EQ(fallbacks, 0);
    EXPECT_EQ(std::vector<char>(owner.region, owner.region + 4096),
              std::vector<char>(4096, 0));
    const auto stats = requester.relay->stats();
    EXPECT_EQ(stats.fallback_ops, 0u);
    EXPECT_EQ(stats.failed_ops, 1u);
    EXPECT_EQ(stats.refused.relay_failed, 1u);
    EXPECT_EQ(stats.refused.total(), 1u);
}

TEST_F(DeviceRelayTest, StrictRelayRoutes) {
    using Route = DeviceRelay::Route;
    using Refusal = DeviceRelay::Refusal;
    DeviceRelayOptions options;
    options.strict = true;
    // Does not apply in strict mode.
    options.min_bytes = 1 << 20;
    // Device memory is not carried here.
    options.device_source = false;
    start(options);
    std::vector<char> data(4096);
    const std::vector<Slice> slices{{data.data(), data.size()}};
    Refusal why{};
    EXPECT_EQ(requester.relay->route(owner.name, remote(0), 4096, slices),
              Route::kRelay);
    // This process's own segment.
    EXPECT_EQ(requester.relay->route(requester.name, remote(0), 4096, slices),
              Route::kEngine);
    // A peer that cannot be reached.
    EXPECT_EQ(
        requester.relay->route("127.0.0.1:1", remote(0), 4096, slices, &why),
        Route::kRefuse);
    EXPECT_EQ(why, Refusal::kNoPeerRelay);
    EXPECT_EQ(requester.relay->route("", remote(0), 4096, slices, &why),
              Route::kRefuse);
    EXPECT_EQ(why, Refusal::kOther);
    // A device buffer, with device_source off.
    requester.staging->device_address = data.data();
    EXPECT_EQ(requester.relay->route(owner.name, remote(0), 4096, slices, &why),
              Route::kRefuse);
    EXPECT_EQ(why, Refusal::kDeviceSource);
    requester.staging->device_address = nullptr;

    // A peer without a relay: its device memory is reachable, its host
    // memory is not.
    requester.relay->setPeerResolver(
        [this](const std::string&) -> std::optional<DeviceRelay::Peer> {
            return DeviceRelay::Peer{"", {{remote(8192), 4096}}};
        });
    EXPECT_EQ(requester.relay->route(owner.name, remote(8192), 4096, slices),
              Route::kEngine);
    EXPECT_EQ(requester.relay->route(owner.name, remote(0), 4096, slices, &why),
              Route::kRefuse);
    EXPECT_EQ(why, Refusal::kNoPeerRelay);

    // A peer that failed is left alone for a while.
    connect(requester, owner);
    owner.relay->removeRegion(owner.region);
    EXPECT_EQ(run({{owner.name, data.data(), remote(0), 4096}},
                  TransferRequest::WRITE),
              ErrorCode::UNAVAILABLE_IN_CURRENT_MODE);
    EXPECT_EQ(requester.relay->route(owner.name, remote(0), 4096, slices, &why),
              Route::kRefuse);
    EXPECT_EQ(why, Refusal::kPeerSuspended);

    // A stopped relay takes nothing, and device memory stays reachable.
    requester.relay->setPeerResolver(
        [this](const std::string&) -> std::optional<DeviceRelay::Peer> {
            return DeviceRelay::Peer{owner.relay->endpoint(),
                                     {{remote(8192), 4096}}};
        });
    requester.relay->stop();
    EXPECT_EQ(requester.relay->route(owner.name, remote(0), 4096, slices, &why),
              Route::kRefuse);
    EXPECT_EQ(why, Refusal::kRelayStopped);
    EXPECT_EQ(requester.relay->route(owner.name, remote(8192), 4096, slices),
              Route::kEngine);
    // Nothing is counted until a transfer is failed for it.
    EXPECT_EQ(requester.relay->stats().refused.no_peer_relay, 0u);
    requester.relay->refuse(Refusal::kNoPeerRelay, owner.name);
    EXPECT_EQ(requester.relay->stats().refused.no_peer_relay, 1u);
}

TEST_F(DeviceRelayTest, WithoutStrictTheEngineTakesWhatTheRelayDoesNot) {
    using Route = DeviceRelay::Route;
    start();
    std::vector<char> data(4096);
    const std::vector<Slice> slices{{data.data(), data.size()}};
    requester.relay->setPeerResolver(
        [](const std::string&) -> std::optional<DeviceRelay::Peer> {
            return DeviceRelay::Peer{"", {}};
        });
    EXPECT_EQ(requester.relay->route(owner.name, remote(0), 4096, slices),
              Route::kEngine);
    EXPECT_EQ(requester.relay->route("", remote(0), 4096, slices),
              Route::kEngine);
    requester.relay->stop();
    EXPECT_EQ(requester.relay->route(owner.name, remote(0), 4096, slices),
              Route::kEngine);
}

TEST(DeviceRelayStagingTest, HostStagingCanSimulateADevice) {
    char buffer[64];
    std::memset(buffer, 7, sizeof(buffer));
    auto plain = MakeHostRelayStaging(kSlot, 3);
    ASSERT_TRUE(plain);
    EXPECT_TRUE(plain->isHostMemory(buffer));
    EXPECT_FALSE(plain->isDeviceMemory(buffer));
    EXPECT_EQ(plain->deviceOf(buffer), -1);

    auto simulated = MakeHostRelayStaging(kSlot, 3, 5);
    ASSERT_TRUE(simulated);
    EXPECT_EQ(simulated->deviceId(), 3);
    EXPECT_FALSE(simulated->isHostMemory(buffer));
    EXPECT_TRUE(simulated->isDeviceMemory(buffer));
    EXPECT_EQ(simulated->deviceOf(buffer), 5);
    // The copies stay plain memory copies.
    ASSERT_TRUE(simulated->copyIn(simulated->base(), buffer, sizeof(buffer)));
    char out[64] = {};
    ASSERT_TRUE(simulated->copyOut(out, simulated->base(), sizeof(out)));
    EXPECT_EQ(std::memcmp(out, buffer, sizeof(out)), 0);
}

// The submitter sends eligible transfers through the relay and the rest, or
// what the relay gives up on, through the transfer engine.
class DeviceRelaySubmitterTest : public DeviceRelayTest {
   protected:
    std::shared_ptr<StorageBackend> backend;
    std::unique_ptr<TransferSubmitter> submitter;

    void startSubmitter(DeviceRelayOptions options = {}) {
        start(options);
        submitter = std::make_unique<TransferSubmitter>(
            *requester.engine, backend, requester.name);
        submitter->setDeviceRelay(requester.relay);
    }

    void TearDown() override {
        if (requester.relay) requester.relay->stop();
        submitter.reset();
        DeviceRelayTest::TearDown();
    }

    Replica::Descriptor replica(size_t offset, size_t size) const {
        return replicaAt(owner.name, remote(offset), size);
    }

    // A replica in this client's own segment, which the submitter copies by
    // itself.
    Replica::Descriptor ownReplica(size_t offset, size_t size) const {
        return replicaAt(requester.name,
                         reinterpret_cast<uint64_t>(requester.region) + offset,
                         size);
    }

    static Replica::Descriptor replicaAt(const std::string& endpoint,
                                         uint64_t address, size_t size) {
        MemoryDescriptor memory;
        memory.buffer_descriptor.size_ = size;
        memory.buffer_descriptor.buffer_address_ = address;
        memory.buffer_descriptor.protocol_ = "tcp";
        memory.buffer_descriptor.transport_endpoint_ = endpoint;
        Replica::Descriptor descriptor;
        descriptor.descriptor_variant = memory;
        descriptor.status = ReplicaStatus::COMPLETE;
        return descriptor;
    }
};

TEST_F(DeviceRelaySubmitterTest, PutAndGetAreRelayed) {
    startSubmitter();
    const size_t size = 2 * kSlot + 100;
    auto data = pattern(size, 11);
    std::vector<Slice> slices{{data.data(), 1000},
                              {data.data() + 1000, size - 1000}};
    auto put =
        submitter->submit(replica(8192, size), slices, TransferRequest::WRITE);
    ASSERT_TRUE(put);
    EXPECT_EQ(put->strategy(), TransferStrategy::DEVICE_RELAY);
    ASSERT_EQ(put->get(), ErrorCode::OK);
    EXPECT_EQ(std::memcmp(owner.region + 8192, data.data(), size), 0);

    std::vector<char> back(size);
    std::vector<Slice> out{{back.data(), size}};
    auto get =
        submitter->submit(replica(8192, size), out, TransferRequest::READ);
    ASSERT_TRUE(get);
    EXPECT_EQ(get->strategy(), TransferStrategy::DEVICE_RELAY);
    ASSERT_EQ(get->get(), ErrorCode::OK);
    EXPECT_EQ(back, data);

    // A range inside the object.
    std::vector<char> part(5000);
    std::vector<Slice> range{{part.data(), part.size()}};
    auto read = submitter->submitRangeRead(replica(8192, size), range, 70000);
    ASSERT_TRUE(read);
    ASSERT_EQ(read->get(), ErrorCode::OK);
    EXPECT_EQ(std::memcmp(part.data(), data.data() + 70000, part.size()), 0);
    EXPECT_EQ(requester.relay->stats().relayed_ops, 3u);
    EXPECT_EQ(requester.relay->stats().fallback_ops, 0u);
}

TEST_F(DeviceRelaySubmitterTest, BatchIsRelayedAsOneOperation) {
    startSubmitter();
    auto a = pattern(3000, 21), b = pattern(kSlot, 22);
    std::vector<Replica::Descriptor> replicas{replica(0, a.size()),
                                              replica(100000, b.size())};
    std::vector<std::vector<Slice>> slices{{{a.data(), a.size()}},
                                           {{b.data(), b.size()}}};
    auto put =
        submitter->submit_batch(replicas, slices, TransferRequest::WRITE);
    ASSERT_TRUE(put);
    EXPECT_EQ(put->strategy(), TransferStrategy::DEVICE_RELAY);
    ASSERT_EQ(put->get(), ErrorCode::OK);
    EXPECT_EQ(std::memcmp(owner.region, a.data(), a.size()), 0);
    EXPECT_EQ(std::memcmp(owner.region + 100000, b.data(), b.size()), 0);
    EXPECT_EQ(requester.relay->stats().relayed_ops, 1u);
}

TEST_F(DeviceRelaySubmitterTest, RejectedTransferFinishesOnTheEngine) {
    startSubmitter();
    // Registered with the engine, yet not a region the relay serves.
    owner.relay->removeRegion(owner.region);
    auto data = pattern(kSlot + 5, 31);
    std::vector<Slice> slices{{data.data(), data.size()}};
    auto put = submitter->submit(replica(4096, data.size()), slices,
                                 TransferRequest::WRITE);
    ASSERT_TRUE(put);
    ASSERT_EQ(put->get(), ErrorCode::OK);
    EXPECT_EQ(std::memcmp(owner.region + 4096, data.data(), data.size()), 0);
    EXPECT_EQ(requester.relay->stats().fallback_ops, 1u);
    EXPECT_EQ(owner.relay->stats().rejected_requests, 1u);

    // With the peer set aside, the next transfer goes straight to the engine.
    std::vector<char> back(data.size());
    std::vector<Slice> out{{back.data(), back.size()}};
    auto get = submitter->submit(replica(4096, data.size()), out,
                                 TransferRequest::READ);
    ASSERT_TRUE(get);
    EXPECT_EQ(get->strategy(), TransferStrategy::TRANSFER_ENGINE);
    ASSERT_EQ(get->get(), ErrorCode::OK);
    EXPECT_EQ(back, data);
    EXPECT_EQ(owner.relay->stats().rejected_requests, 1u);
}

// Tiered placement spreads the replicas of one batch: this client's own
// segment, a host segment of the peer, device memory of the peer. Each part
// takes its own path and the batch completes as one.
TEST_F(DeviceRelaySubmitterTest, MixedBatchTakesEachReplicaItsOwnWay) {
    startSubmitter();
    // The upper half of the peer's region stands for its device memory,
    // which the device transport reaches in one hop.
    requester.relay->setPeerResolver(
        [this](const std::string& peer) -> std::optional<DeviceRelay::Peer> {
            if (peer != owner.name) return std::nullopt;
            return DeviceRelay::Peer{owner.relay->endpoint(),
                                     {{remote(kRegion / 2), kRegion / 2}}};
        });
    auto own = pattern(5000, 51), dram = pattern(kSlot + 7, 52),
         hbm = pattern(3000, 53);
    std::vector<Replica::Descriptor> replicas{ownReplica(100, own.size()),
                                              replica(0, dram.size()),
                                              replica(kRegion / 2, hbm.size())};
    std::vector<std::vector<Slice>> slices{{{own.data(), own.size()}},
                                           {{dram.data(), dram.size()}},
                                           {{hbm.data(), hbm.size()}}};
    auto put =
        submitter->submit_batch(replicas, slices, TransferRequest::WRITE);
    ASSERT_TRUE(put);
    ASSERT_EQ(put->get(), ErrorCode::OK);
    EXPECT_EQ(std::memcmp(requester.region + 100, own.data(), own.size()), 0);
    EXPECT_EQ(std::memcmp(owner.region, dram.data(), dram.size()), 0);
    EXPECT_EQ(std::memcmp(owner.region + kRegion / 2, hbm.data(), hbm.size()),
              0);
    // Only the peer's host memory went through the relay.
    EXPECT_EQ(requester.relay->stats().relayed_ops, 1u);
    EXPECT_EQ(requester.relay->stats().relayed_bytes, dram.size());

    std::vector<char> own2(own.size()), dram2(dram.size()), hbm2(hbm.size());
    std::vector<std::vector<Slice>> out{{{own2.data(), own2.size()}},
                                        {{dram2.data(), dram2.size()}},
                                        {{hbm2.data(), hbm2.size()}}};
    auto get = submitter->submit_batch(replicas, out, TransferRequest::READ);
    ASSERT_TRUE(get);
    ASSERT_EQ(get->get(), ErrorCode::OK);
    EXPECT_EQ(own2, own);
    EXPECT_EQ(dram2, dram);
    EXPECT_EQ(hbm2, hbm);
    auto stats = requester.relay->stats();
    EXPECT_EQ(stats.relayed_ops, 2u);
    EXPECT_EQ(stats.relayed_bytes, 2 * dram.size());
    EXPECT_EQ(stats.fallback_ops, 0u);

    // Alone, a replica in the peer's device memory goes to the engine.
    std::vector<char> hbm3(hbm.size());
    std::vector<Slice> single{{hbm3.data(), hbm3.size()}};
    auto direct = submitter->submit(replica(kRegion / 2, hbm.size()), single,
                                    TransferRequest::READ);
    ASSERT_TRUE(direct);
    EXPECT_EQ(direct->strategy(), TransferStrategy::TRANSFER_ENGINE);
    ASSERT_EQ(direct->get(), ErrorCode::OK);
    EXPECT_EQ(hbm3, hbm);
    EXPECT_EQ(requester.relay->stats().relayed_ops, 2u);
}

// A batch whose replicas all take one path stays one batch.
TEST_F(DeviceRelaySubmitterTest, BatchOnOnePathIsNotCut) {
    startSubmitter();
    auto own = pattern(4000, 54), more = pattern(5000, 55);
    std::vector<Replica::Descriptor> replicas{ownReplica(0, own.size()),
                                              ownReplica(8192, more.size())};
    std::vector<std::vector<Slice>> slices{{{own.data(), own.size()}},
                                           {{more.data(), more.size()}}};
    auto put =
        submitter->submit_batch(replicas, slices, TransferRequest::WRITE);
    ASSERT_TRUE(put);
    EXPECT_EQ(put->strategy(), TransferStrategy::LOCAL_MEMCPY);
    ASSERT_EQ(put->get(), ErrorCode::OK);
    EXPECT_EQ(std::memcmp(requester.region, own.data(), own.size()), 0);
    EXPECT_EQ(std::memcmp(requester.region + 8192, more.data(), more.size()),
              0);
    EXPECT_EQ(requester.relay->stats().relayed_ops, 0u);
}

// The peer runs no relay: its host memory is only reachable through the
// engine, and its device memory directly.
DeviceRelay::PeerResolver NoRelayAt(const std::string& name,
                                    uint64_t device_base,
                                    uint64_t device_size) {
    return [=](const std::string& peer) -> std::optional<DeviceRelay::Peer> {
        if (peer != name) return std::nullopt;
        return DeviceRelay::Peer{"", {{device_base, device_size}}};
    };
}

TEST_F(DeviceRelaySubmitterTest, StrictRelayKeepsHostMemoryOffTheEngine) {
    DeviceRelayOptions options;
    options.strict = true;
    startSubmitter(options);
    requester.relay->setPeerResolver(
        NoRelayAt(owner.name, remote(kRegion / 2), kRegion / 2));
    auto data = pattern(5000, 62);
    const std::vector<char> untouched(data.size(), 0);
    std::vector<Slice> slices{{data.data(), data.size()}};

    // Host memory of the peer: refused, nothing written.
    auto put = submitter->submit(replica(0, data.size()), slices,
                                 TransferRequest::WRITE);
    ASSERT_TRUE(put);
    EXPECT_EQ(put->get(), ErrorCode::UNAVAILABLE_IN_CURRENT_MODE);
    EXPECT_EQ(std::vector<char>(owner.region, owner.region + data.size()),
              untouched);
    EXPECT_EQ(requester.relay->stats().refused.no_peer_relay, 1u);

    // Device memory of the peer goes straight to the engine as ever.
    auto direct = submitter->submit(replica(kRegion / 2, data.size()), slices,
                                    TransferRequest::WRITE);
    ASSERT_TRUE(direct);
    EXPECT_EQ(direct->strategy(), TransferStrategy::TRANSFER_ENGINE);
    ASSERT_EQ(direct->get(), ErrorCode::OK);
    EXPECT_EQ(std::memcmp(owner.region + kRegion / 2, data.data(), data.size()),
              0);

    // A batch with one part out of reach fails as a whole, before any of
    // it moves: the worker's own segment is not written either.
    std::vector<Replica::Descriptor> replicas{ownReplica(0, data.size()),
                                              replica(8192, data.size())};
    std::vector<std::vector<Slice>> batch{{{data.data(), data.size()}},
                                          {{data.data(), data.size()}}};
    auto both =
        submitter->submit_batch(replicas, batch, TransferRequest::WRITE);
    ASSERT_TRUE(both);
    EXPECT_EQ(both->get(), ErrorCode::UNAVAILABLE_IN_CURRENT_MODE);
    EXPECT_EQ(
        std::vector<char>(requester.region, requester.region + data.size()),
        untouched);
    EXPECT_EQ(requester.relay->stats().refused.no_peer_relay, 2u);

    // A relay that gives up does not fall back either.
    connect(requester, owner);
    owner.relay->removeRegion(owner.region);
    auto refused = submitter->submit(replica(4096, data.size()), slices,
                                     TransferRequest::WRITE);
    ASSERT_TRUE(refused);
    EXPECT_EQ(refused->get(), ErrorCode::UNAVAILABLE_IN_CURRENT_MODE);
    EXPECT_EQ(std::vector<char>(owner.region + 4096,
                                owner.region + 4096 + data.size()),
              untouched);
    const auto stats = requester.relay->stats();
    EXPECT_EQ(stats.refused.relay_failed, 1u);
    EXPECT_EQ(stats.fallback_ops, 0u);
}

TEST_F(DeviceRelaySubmitterTest, WithoutStrictTheEngineTakesHostMemory) {
    startSubmitter();
    requester.relay->setPeerResolver(
        NoRelayAt(owner.name, remote(kRegion / 2), kRegion / 2));
    auto data = pattern(5000, 63);
    std::vector<Slice> slices{{data.data(), data.size()}};
    auto put = submitter->submit(replica(0, data.size()), slices,
                                 TransferRequest::WRITE);
    ASSERT_TRUE(put);
    EXPECT_EQ(put->strategy(), TransferStrategy::TRANSFER_ENGINE);
    ASSERT_EQ(put->get(), ErrorCode::OK);
    EXPECT_EQ(std::memcmp(owner.region, data.data(), data.size()), 0);
    EXPECT_EQ(requester.relay->stats().refused.total(), 0u);
}

TEST(DeviceRelayConfigTest, ReadsTheEnvironment) {
    for (const char* name :
         {"MC_STORE_DEVICE_RELAY_SIZE_MB", "MC_STORE_DEVICE_RELAY_SLOT_MB",
          "MC_STORE_DEVICE_RELAY_DEVICES", "MC_STORE_DEVICE_RELAY_SAME_HOST",
          "MC_STORE_DEVICE_RELAY_MIN_BYTES"})
        unsetenv(name);
    EXPECT_EQ(DeviceRelayConfig::FromEnvironment().staging_bytes, 0u);

    setenv("MC_STORE_DEVICE_RELAY_SIZE_MB", "256", 1);
    auto config = DeviceRelayConfig::FromEnvironment();
    EXPECT_EQ(config.staging_bytes, 256ull << 20);
    EXPECT_EQ(config.slot_bytes, 16ull << 20);
    // Every device the process sees.
    EXPECT_TRUE(config.devices.empty());
    EXPECT_FALSE(config.same_host);
    EXPECT_EQ(config.min_bytes, 0u);

    setenv("MC_STORE_DEVICE_RELAY_SLOT_MB", "64", 1);
    setenv("MC_STORE_DEVICE_RELAY_DEVICES", "3, 0,3", 1);
    setenv("MC_STORE_DEVICE_RELAY_SAME_HOST", "1", 1);
    setenv("MC_STORE_DEVICE_RELAY_MIN_BYTES", "65536", 1);
    config = DeviceRelayConfig::FromEnvironment();
    EXPECT_EQ(config.slot_bytes, 64ull << 20);
    EXPECT_EQ(config.devices, (std::vector<int32_t>{3, 0}));
    EXPECT_TRUE(config.same_host);
    EXPECT_EQ(config.min_bytes, 65536u);

    // A list that cannot be read turns the relay off rather than on for
    // devices nobody asked for.
    for (const char* devices : {"0,x", "-1", "1,,2", "0;1"}) {
        setenv("MC_STORE_DEVICE_RELAY_DEVICES", devices, 1);
        EXPECT_EQ(DeviceRelayConfig::FromEnvironment().staging_bytes, 0u)
            << devices;
    }
    setenv("MC_STORE_DEVICE_RELAY_DEVICES", " ", 1);
    EXPECT_EQ(DeviceRelayConfig::FromEnvironment().staging_bytes, 256ull << 20);

    // One slot cannot serve both roles.
    setenv("MC_STORE_DEVICE_RELAY_SLOT_MB", "200", 1);
    EXPECT_EQ(DeviceRelayConfig::FromEnvironment().staging_bytes, 0u);
    for (const char* name :
         {"MC_STORE_DEVICE_RELAY_SIZE_MB", "MC_STORE_DEVICE_RELAY_SLOT_MB",
          "MC_STORE_DEVICE_RELAY_DEVICES", "MC_STORE_DEVICE_RELAY_SAME_HOST",
          "MC_STORE_DEVICE_RELAY_MIN_BYTES"})
        unsetenv(name);
}

constexpr const char* kRelayVariables[] = {
    "MC_STORE_DEVICE_RELAY_SIZE_MB",
    "MC_STORE_DEVICE_RELAY_SLOT_MB",
    "MC_STORE_DEVICE_RELAY_DEVICES",
    "MC_STORE_DEVICE_RELAY_SAME_HOST",
    "MC_STORE_DEVICE_RELAY_MIN_BYTES",
    "MC_STORE_DEVICE_RELAY_DEVICE_SOURCE",
    "MC_STORE_DEVICE_RELAY_DEVICE_BUFFERS",
    "MC_STORE_DEVICE_RELAY_PORT",
    "MC_STORE_DEVICE_RELAY_HOST_STAGING",
    "MC_STORE_DEVICE_RELAY_SIM_DEVICE",
    "MC_STORE_DEVICE_RELAY_PEERS",
    "MC_STORE_DEVICE_RELAY_STRICT"};

TEST(DeviceRelayConfigTest, StrictOutlivesARelayLeftOff) {
    for (const char* name : kRelayVariables) unsetenv(name);
    EXPECT_FALSE(DeviceRelayConfig::FromEnvironment().strict);
    setenv("MC_STORE_DEVICE_RELAY_STRICT", "1", 1);
    auto config = DeviceRelayConfig::FromEnvironment();
    EXPECT_TRUE(config.strict);
    EXPECT_EQ(config.staging_bytes, 0u);
    setenv("MC_STORE_DEVICE_RELAY_SIZE_MB", "64", 1);
    config = DeviceRelayConfig::FromEnvironment();
    EXPECT_TRUE(config.strict);
    EXPECT_EQ(config.staging_bytes, 64ull << 20);
    // A setting that turns the relay off leaves it strict.
    setenv("MC_STORE_DEVICE_RELAY_DEVICES", "x", 1);
    config = DeviceRelayConfig::FromEnvironment();
    EXPECT_TRUE(config.strict);
    EXPECT_EQ(config.staging_bytes, 0u);
    setenv("MC_STORE_DEVICE_RELAY_DEVICES", "0", 1);
    setenv("MC_STORE_DEVICE_RELAY_SLOT_MB", "32", 1);
    config = DeviceRelayConfig::FromEnvironment();
    EXPECT_TRUE(config.strict);
    EXPECT_EQ(config.staging_bytes, 64ull << 20);
    // Two slots do not fit.
    setenv("MC_STORE_DEVICE_RELAY_SLOT_MB", "33", 1);
    config = DeviceRelayConfig::FromEnvironment();
    EXPECT_TRUE(config.strict);
    EXPECT_EQ(config.staging_bytes, 0u);
    for (const char* name : kRelayVariables) unsetenv(name);
}

TEST(DeviceRelayConfigTest, ReadsDeviceSourcePortAndTheTestMode) {
    for (const char* name : kRelayVariables) unsetenv(name);
    setenv("MC_STORE_DEVICE_RELAY_SIZE_MB", "64", 1);
    auto config = DeviceRelayConfig::FromEnvironment();
    EXPECT_EQ(config.staging_bytes, 64ull << 20);
    // Device memory is carried unless switched off.
    EXPECT_TRUE(config.device_source);
    EXPECT_EQ(config.port, 0);
    EXPECT_EQ(config.host_staging_devices, 0u);
    EXPECT_FALSE(config.simulated_device);
    EXPECT_TRUE(config.peers.empty());

    setenv("MC_STORE_DEVICE_RELAY_DEVICE_SOURCE", "0", 1);
    EXPECT_FALSE(DeviceRelayConfig::FromEnvironment().device_source);
    // The older name counts only when the new one is unset.
    setenv("MC_STORE_DEVICE_RELAY_DEVICE_BUFFERS", "1", 1);
    EXPECT_FALSE(DeviceRelayConfig::FromEnvironment().device_source);
    unsetenv("MC_STORE_DEVICE_RELAY_DEVICE_SOURCE");
    setenv("MC_STORE_DEVICE_RELAY_DEVICE_BUFFERS", "0", 1);
    EXPECT_FALSE(DeviceRelayConfig::FromEnvironment().device_source);
    setenv("MC_STORE_DEVICE_RELAY_DEVICE_BUFFERS", "1", 1);

    setenv("MC_STORE_DEVICE_RELAY_PORT", "17900", 1);
    // Settings of the test mode mean nothing without it.
    setenv("MC_STORE_DEVICE_RELAY_SIM_DEVICE", "1", 1);
    setenv("MC_STORE_DEVICE_RELAY_PEERS", "nonsense", 1);
    config = DeviceRelayConfig::FromEnvironment();
    EXPECT_EQ(config.staging_bytes, 64ull << 20);
    EXPECT_TRUE(config.device_source);
    EXPECT_EQ(config.port, 17900);
    EXPECT_FALSE(config.simulated_device);
    EXPECT_TRUE(config.peers.empty());

    setenv("MC_STORE_DEVICE_RELAY_HOST_STAGING", "2", 1);
    setenv("MC_STORE_DEVICE_RELAY_PEERS",
           "10.0.0.2:12345=10.0.0.2:17900, 10.0.0.3 = 10.0.0.3:17901", 1);
    config = DeviceRelayConfig::FromEnvironment();
    EXPECT_EQ(config.host_staging_devices, 2u);
    EXPECT_EQ(config.simulated_device, std::optional<int32_t>(1));
    EXPECT_EQ(config.peers.size(), 2u);
    EXPECT_EQ(config.peers["10.0.0.2:12345"], "10.0.0.2:17900");
    EXPECT_EQ(config.peers["10.0.0.3"], "10.0.0.3:17901");

    // A value that cannot be read turns the relay off.
    const std::pair<const char*, const char*> bad[] = {
        {"MC_STORE_DEVICE_RELAY_PORT", "70000"},
        {"MC_STORE_DEVICE_RELAY_HOST_STAGING", "65"},
        {"MC_STORE_DEVICE_RELAY_SIM_DEVICE", "x"},
        {"MC_STORE_DEVICE_RELAY_SIM_DEVICE", "-1"},
        {"MC_STORE_DEVICE_RELAY_PEERS", "a=b"},
        {"MC_STORE_DEVICE_RELAY_PEERS", "a=b:1,c"},
        {"MC_STORE_DEVICE_RELAY_PEERS", "=b:1"},
        {"MC_STORE_DEVICE_RELAY_PEERS", "a=b:port"},
    };
    for (const auto& [name, value] : bad) {
        const std::string good = std::getenv(name);
        setenv(name, value, 1);
        EXPECT_EQ(DeviceRelayConfig::FromEnvironment().staging_bytes, 0u)
            << name << "=" << value;
        setenv(name, good.c_str(), 1);
    }
    EXPECT_EQ(DeviceRelayConfig::FromEnvironment().staging_bytes, 64ull << 20);
    for (const char* name : kRelayVariables) unsetenv(name);
}

TEST(DeviceSegmentConfigTest, ReadsTheEnvironment) {
    unsetenv("MC_STORE_SEGMENT_DEVICE");
    auto config = DeviceSegmentConfig::FromEnvironment();
    EXPECT_FALSE(config.device);
    EXPECT_FALSE(config.invalid);

    setenv("MC_STORE_SEGMENT_DEVICE", " 3 ", 1);
    config = DeviceSegmentConfig::FromEnvironment();
    EXPECT_EQ(config.device, std::optional<int32_t>(3));
    EXPECT_FALSE(config.invalid);

    setenv("MC_STORE_SEGMENT_DEVICE", "", 1);
    EXPECT_FALSE(DeviceSegmentConfig::FromEnvironment().device);

    for (const char* value : {"-1", "gpu3", "1,2", "0x"}) {
        setenv("MC_STORE_SEGMENT_DEVICE", value, 1);
        config = DeviceSegmentConfig::FromEnvironment();
        EXPECT_TRUE(config.invalid) << value;
        EXPECT_FALSE(config.device) << value;
    }
    unsetenv("MC_STORE_SEGMENT_DEVICE");
}

TEST(DeviceSegmentTest, NeedsADeviceThatExists) {
    // Either no accelerator at all, or none with this ordinal.
    EXPECT_EQ(AllocateStoreDeviceSegment(1 << 20, 1 << 20), nullptr);
    EXPECT_EQ(AllocateStoreDeviceSegment(1 << 20, -1), nullptr);
    FreeStoreDeviceSegment(nullptr);
}

}  // namespace
}  // namespace mooncake::store
