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

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include "transfer_engine.h"
#include "transfer_task.h"
#include "types.h"

namespace mooncake::store {

// Moves host memory between two Store clients through device memory:
//
//   host buffer -> local staging -> peer staging -> peer host segment
//
// The middle hop is an ordinary transfer between two registered device
// buffers, so it takes whatever link the device transport has between the two
// accelerators (a UALink fabric between trays, for instance). The transfer
// engine cannot do the two outer hops by itself: only the process owning a
// host buffer can copy it to or from its accelerator. Each client therefore
// runs a small RPC service; the client starting a transfer stages its side
// and asks the segment owner to do the rest.
//
// With DeviceRelayOptions::device_source (on by default) the client starting
// a transfer may hold its side in device memory too (a KV cache on the GPU,
// say):
//
//   device buffer -> local staging (copy on the device) -> peer staging
//                 -> peer host segment
//
// Only the owner's side has to be host memory. A target in device memory of
// the peer is never relayed: the device transport reaches it in one hop.
//
// The staging copies return only once the copy has finished (see
// AcceleratorDevice::Copy): a slot is handed to the peer, or to the next
// round, right after its copy returns.

// Location under which a client registers its staging memory. Device
// transports publish the location as the buffer name, which is how peers
// learn the address of the relay service: "device-relay:<host>:<port>".
inline constexpr std::string_view kDeviceRelayLocationPrefix = "device-relay:";

// Staging memory on one device and the copies between it and local memory:
// host memory, or device memory of this process. A copy returns once it has
// finished.
class DeviceRelayStaging {
   public:
    virtual ~DeviceRelayStaging() = default;
    // The device the memory is on, as the process numbers its devices.
    virtual int32_t deviceId() const = 0;
    virtual void* base() const = 0;
    virtual size_t size() const = 0;
    virtual bool copyIn(void* staging, const void* local, size_t length) = 0;
    virtual bool copyOut(void* local, const void* staging, size_t length) = 0;
    virtual bool isHostMemory(const void* address) const = 0;
    // Device memory this process can copy from and to (not host memory).
    virtual bool isDeviceMemory(const void*) const { return false; }
    // The device `address` is on, or -1 for memory of no device.
    virtual int32_t deviceOf(const void* address) const {
        return isDeviceMemory(address) ? deviceId() : -1;
    }
};

// `bytes` of device memory on each of `devices`, or on every device the
// process sees when the list is empty. A device that cannot provide the
// memory is left out; the result is empty when none can, or when this build
// supports no accelerator.
std::vector<std::unique_ptr<DeviceRelayStaging>> MakeAcceleratorRelayStagings(
    size_t bytes, const std::vector<int32_t>& devices = {});

// Host memory standing in for device memory, to run the relay without an
// accelerator. With `simulated_device`, every buffer of the process counts
// as device memory of that device, which runs the path for device buffers
// without an accelerator too.
std::unique_ptr<DeviceRelayStaging> MakeHostRelayStaging(
    size_t bytes, int32_t device_id = 0,
    std::optional<int32_t> simulated_device = std::nullopt);

struct DeviceRelayOptions {
    // Largest piece moved in one round. The staging memory of a device is
    // cut into slots of this size: half stage this client's transfers, half
    // serve peers.
    size_t slot_bytes = 16ull << 20;
    // Also relay to other processes on this host.
    bool same_host = false;
    // Smaller transfers stay on the transfer engine.
    size_t min_bytes = 0;
    // Also relay transfers whose local buffer is device memory of this
    // process (an engine's registered KV pool): the slot copy is device to
    // device. A round then takes a slot on the buffer's device when one is
    // free, else the next device's in turn.
    bool device_source = true;
    std::chrono::milliseconds rpc_timeout{60000};
    // How long a peer that failed, or has no relay, is left alone, and how
    // long what is known about a peer is trusted.
    std::chrono::milliseconds peer_retry{30000};
    // The staging memory is host memory standing in for device memory (a
    // test mode). The middle hop takes whatever transport the engine has,
    // and since a host buffer carries no relay location, peers are found in
    // `peers` instead of the segment descriptors.
    bool host_staging = false;
    // Relay endpoints ("<host>:<port>") by segment name, or by host for
    // every segment of that host, for host staging.
    std::unordered_map<std::string, std::string> peers;
    // Host memory of another host goes through the relay or not at all:
    // what the relay cannot take, or gives up on, fails with
    // UNAVAILABLE_IN_CURRENT_MODE instead of going to the transfer engine,
    // which could carry it over the network. This process's own segments,
    // peers on this host and device memory of peers keep their paths.
    // min_bytes does not apply.
    bool strict = false;
};

// `length` bytes between `local` and address `remote` of the segment
// `endpoint` owns.
struct DeviceRelayTransfer {
    std::string endpoint;
    void* local = nullptr;
    uint64_t remote = 0;
    uint64_t length = 0;
};

struct DeviceRelayStats {
    uint64_t relayed_ops = 0;
    uint64_t relayed_bytes = 0;
    // Finished by the transfer engine after the relay gave up.
    uint64_t fallback_ops = 0;
    uint64_t failed_ops = 0;
    uint64_t served_requests = 0;
    uint64_t served_bytes = 0;
    uint64_t rejected_requests = 0;
    uint64_t retired_slots = 0;
    // Relayed operations whose local buffers were device memory.
    uint64_t device_source_ops = 0;
    // Strict mode: transfers failed rather than handed to the transfer
    // engine, by reason.
    struct Refused {
        // The relay is not running, or has no staging slot left.
        uint64_t relay_stopped = 0;
        // The peer runs no relay, cannot be reached, or has no device link.
        uint64_t no_peer_relay = 0;
        // The peer failed recently and is left alone for a while.
        uint64_t peer_suspended = 0;
        // A local buffer the relay does not carry: device memory with
        // device_source off, or memory of no device of this process.
        uint64_t device_source = 0;
        // The relay gave up on it.
        uint64_t relay_failed = 0;
        // No endpoint, or a slice without memory.
        uint64_t other = 0;

        uint64_t total() const {
            return relay_stopped + no_peer_relay + peer_suspended +
                   device_source + relay_failed + other;
        }
    } refused;
    // Bytes staged on each device, for either role.
    struct Device {
        int32_t device_id = 0;
        uint64_t bytes = 0;
    };
    std::vector<Device> devices;
};

enum class DeviceRelayRoute {
    kRelay,
    // The transfer engine: device memory of the peer, a peer on this host,
    // this process, or (without strict mode) whatever the relay does not
    // take.
    kEngine,
    // Strict mode: host memory of another host the relay cannot take.
    kRefuse,
};

// Why the relay does not take a transfer; see DeviceRelayStats::Refused.
enum class DeviceRelayRefusal {
    kRelayStopped,
    kNoPeerRelay,
    kPeerSuspended,
    kDeviceSource,
    kRelayFailed,
    kOther,
};

class DeviceRelay {
   public:
    // `segment_name` is the name peers open this client's transfer engine
    // segment with. Rounds take the staging buffers in turn, so every device
    // carries its share of the traffic.
    DeviceRelay(std::shared_ptr<TransferEngine> engine,
                std::vector<std::unique_ptr<DeviceRelayStaging>> stagings,
                DeviceRelayOptions options, std::string segment_name);
    ~DeviceRelay();
    DeviceRelay(const DeviceRelay&) = delete;
    DeviceRelay& operator=(const DeviceRelay&) = delete;

    // Registers the staging memory and starts serving peers, which reach the
    // service at `advertised_host`. Port zero selects a free port.
    bool start(const std::string& listen_address,
               const std::string& advertised_host, uint16_t port = 0);
    // "<advertised_host>:<port>" once started.
    const std::string& endpoint() const;
    // Finishes the transfers already submitted and stops serving. Later
    // transfers are not taken; the destructor does the same.
    void stop();

    // Host memory peers may read and write through the relay. removeRegion
    // returns once no request is using the region.
    void addRegion(void* base, size_t bytes);
    void removeRegion(void* base);

    struct Peer {
        std::string rpc_endpoint;
        // Device buffers of the peer: targets inside them are not relayed.
        std::vector<std::pair<uint64_t, uint64_t>> device_ranges;
    };
    // Replaces the lookup in the transfer engine's segment descriptors.
    using PeerResolver =
        std::function<std::optional<Peer>(const std::string& endpoint)>;
    void setPeerResolver(PeerResolver resolver);

    // Where a transfer between `slices` and [remote, remote + length) of
    // `endpoint` goes.
    using Route = DeviceRelayRoute;
    using Refusal = DeviceRelayRefusal;
    // `reason` tells why the relay does not take it, when it does not.
    Route route(const std::string& endpoint, uint64_t remote, uint64_t length,
                const std::vector<Slice>& slices, Refusal* reason = nullptr);
    // route() == Route::kRelay.
    bool eligible(const std::string& endpoint, uint64_t remote, uint64_t length,
                  const std::vector<Slice>& slices);
    bool strict() const;
    // Counts a transfer failed for strict mode, and logs it at a bounded
    // rate.
    void refuse(Refusal reason, const std::string& endpoint);

    // Runs the transfers in order. `fallback` redoes all of them on the
    // transfer engine when the relay gives up, which it only does once the
    // peer has stopped touching the memory involved. In strict mode it is
    // not run: the operation fails with UNAVAILABLE_IN_CURRENT_MODE.
    using Fallback = std::function<ErrorCode()>;
    std::shared_ptr<OperationState> submit(
        std::vector<DeviceRelayTransfer> transfers,
        TransferRequest::OpCode opcode, Fallback fallback);

    DeviceRelayStats stats() const;

   private:
    class Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace mooncake::store
