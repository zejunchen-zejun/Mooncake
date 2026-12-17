#include "config/device_relay_config.h"

#include <algorithm>
#include <limits>
#include <string>

#include <glog/logging.h>

#include "ascii_string.h"
#include "environ.h"
#include "environment_variables.h"
#include "integer_parser.h"

namespace mooncake {

std::optional<std::vector<int32_t>> ParseDeviceRelayDevices(
    std::string_view text) {
    std::vector<int32_t> devices;
    while (true) {
        const size_t comma = text.find(',');
        const auto id = TryParseInteger<int32_t>(
            text.substr(0, comma), {.trim_ascii_whitespace = true});
        if (!id || *id < 0) return std::nullopt;
        if (std::find(devices.begin(), devices.end(), *id) == devices.end())
            devices.push_back(*id);
        if (comma == std::string_view::npos) return devices;
        text.remove_prefix(comma + 1);
    }
}

std::optional<std::unordered_map<std::string, std::string>>
ParseDeviceRelayPeers(std::string_view text) {
    std::unordered_map<std::string, std::string> peers;
    while (true) {
        const size_t comma = text.find(',');
        const std::string_view entry = text.substr(0, comma);
        const size_t equals = entry.find('=');
        if (equals == std::string_view::npos) return std::nullopt;
        const auto key = TrimAsciiWhitespace(entry.substr(0, equals));
        const auto endpoint = TrimAsciiWhitespace(entry.substr(equals + 1));
        // The endpoint needs a port.
        const size_t colon = endpoint.rfind(':');
        if (key.empty() || colon == std::string_view::npos || colon == 0 ||
            !TryParseInteger<uint16_t>(endpoint.substr(colon + 1)))
            return std::nullopt;
        peers[std::string(key)] = std::string(endpoint);
        if (comma == std::string_view::npos) return peers;
        text.remove_prefix(comma + 1);
    }
}

DeviceRelayConfig DeviceRelayConfig::FromEnvironment() {
    using Variables = DeviceRelayEnvironmentVariables;
    constexpr uint64_t kMiB = 1ull << 20;
    DeviceRelayConfig config;
    // Strictness outlives everything else: a relay left off by a bad
    // setting must not let host memory of other hosts go to the network.
    config.strict =
        Environ::ReadOr(Variables::MC_STORE_DEVICE_RELAY_STRICT, false);
    auto off = [strict = config.strict] {
        DeviceRelayConfig config;
        config.strict = strict;
        return config;
    };
    const uint64_t size_mb =
        Environ::ReadOr(Variables::MC_STORE_DEVICE_RELAY_SIZE_MB, uint64_t{0});
    if (size_mb == 0) return config;

    const uint64_t slot_mb = Environ::ReadOr(
        Variables::MC_STORE_DEVICE_RELAY_SLOT_MB, config.slot_bytes / kMiB);
    // One slot for each role is the least a device can run with.
    if (slot_mb == 0 || size_mb / slot_mb < 2 ||
        size_mb > std::numeric_limits<size_t>::max() / kMiB) {
        LOG(WARNING) << "MC_STORE_DEVICE_RELAY_SIZE_MB=" << size_mb
                     << " does not hold two slots of " << slot_mb
                     << " MiB, device relay stays off";
        return config;
    }
    config.staging_bytes = size_mb * kMiB;
    config.slot_bytes = slot_mb * kMiB;

    const std::string devices = Environ::ReadOr(
        Variables::MC_STORE_DEVICE_RELAY_DEVICES, std::string());
    if (!TrimAsciiWhitespace(devices).empty()) {
        auto parsed = ParseDeviceRelayDevices(devices);
        if (!parsed) {
            LOG(WARNING) << "MC_STORE_DEVICE_RELAY_DEVICES=" << devices
                         << " is not a list of device ids, device relay "
                            "stays off";
            return off();
        }
        config.devices = std::move(*parsed);
    }
    config.same_host =
        Environ::ReadOr(Variables::MC_STORE_DEVICE_RELAY_SAME_HOST, false);
    config.min_bytes = Environ::ReadOr(
        Variables::MC_STORE_DEVICE_RELAY_MIN_BYTES, uint64_t{0});
    // On unless switched off; the older name counts when the new one is
    // unset.
    config.device_source = Environ::ReadOr(
        Variables::MC_STORE_DEVICE_RELAY_DEVICE_SOURCE,
        Environ::ReadOr(Variables::MC_STORE_DEVICE_RELAY_DEVICE_BUFFERS, true));

    const uint64_t port =
        Environ::ReadOr(Variables::MC_STORE_DEVICE_RELAY_PORT, uint64_t{0});
    if (port > std::numeric_limits<uint16_t>::max()) {
        LOG(WARNING) << "MC_STORE_DEVICE_RELAY_PORT=" << port
                     << " is not a port, device relay stays off";
        return off();
    }
    config.port = static_cast<uint16_t>(port);

    // Test mode, which every setting below belongs to.
    const uint64_t host_staging = Environ::ReadOr(
        Variables::MC_STORE_DEVICE_RELAY_HOST_STAGING, uint64_t{0});
    if (host_staging == 0) return config;
    constexpr uint64_t kMaxSimulatedDevices = 64;
    if (host_staging > kMaxSimulatedDevices) {
        LOG(WARNING) << "MC_STORE_DEVICE_RELAY_HOST_STAGING=" << host_staging
                     << " asks for more than " << kMaxSimulatedDevices
                     << " simulated devices, device relay stays off";
        return off();
    }
    config.host_staging_devices = host_staging;
    const std::string simulated = Environ::ReadOr(
        Variables::MC_STORE_DEVICE_RELAY_SIM_DEVICE, std::string());
    if (!TrimAsciiWhitespace(simulated).empty()) {
        const auto device = TryParseInteger<int32_t>(
            simulated, {.trim_ascii_whitespace = true});
        if (!device || *device < 0) {
            LOG(WARNING) << "MC_STORE_DEVICE_RELAY_SIM_DEVICE=" << simulated
                         << " is not a device id, device relay stays off";
            return off();
        }
        config.simulated_device = *device;
    }
    const std::string peers =
        Environ::ReadOr(Variables::MC_STORE_DEVICE_RELAY_PEERS, std::string());
    if (!TrimAsciiWhitespace(peers).empty()) {
        auto parsed = ParseDeviceRelayPeers(peers);
        if (!parsed) {
            LOG(WARNING) << "MC_STORE_DEVICE_RELAY_PEERS=" << peers
                         << " is not a list of <segment>=<host>:<port>, "
                            "device relay stays off";
            return off();
        }
        config.peers = std::move(*parsed);
    }
    return config;
}

}  // namespace mooncake
