#!/usr/bin/env python3
"""Multi-process CPU check of tiered P/D placement through the device relay.

Runs without a GPU: the relay stages in host memory
(MC_STORE_DEVICE_RELAY_HOST_STAGING) and, for the device-memory path, treats
every buffer of the worker as memory of a simulated device
(MC_STORE_DEVICE_RELAY_SIM_DEVICE). Every hop is TCP loopback here; what is
checked is the Store-level behaviour around it.

Processes:
  master   mooncake_master with MC_MASTER_STRICT_PREFERRED_SEGMENTS=1
  owner    a D-side DRAM owner: a host segment and a relay service
  plain    a peer without a relay; the worker's PEERS entry for it points at
           a dead port, so a relayed transfer to it fails and falls back
  worker   a P-side worker per mode: a small own segment, then the owner
           (preferred_segments=[own, owner], placed strictly in that order)

Modes:
  host        host buffers through the relay
  device      a simulated device (MC_STORE_DEVICE_RELAY_DEVICE_SOURCE is on by
              default): every relayed operation is a device-memory one, staged
              on the buffer's device
  device-off  the same buffers with MC_STORE_DEVICE_RELAY_DEVICE_SOURCE=0: not
              relayed, the engine carries them
  strict      MC_STORE_DEVICE_RELAY_STRICT=1: the peer without a working
              relay is refused instead of falling back

Usage (inside the CPU container):
  python3 device_relay_cpu_check.py --master <mooncake_master> \
      [--pythonpath <dir holding the mooncake package>]
"""

import argparse
import ctypes
import json
import mmap
import os
import re
import socket
import subprocess
import sys
import time

OBJECT = 1 << 20
OBJECTS = 40
OWN_MB = 16
OWNER_MB = 512
PLAIN_MB = 64
PLAIN_OBJECTS = 3


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def wait_port(port, timeout=60):
    deadline = time.time() + timeout
    while time.time() < deadline:
        with socket.socket() as s:
            if s.connect_ex(("127.0.0.1", port)) == 0:
                return True
        time.sleep(0.2)
    return False


def fill(view, offset, size, seed):
    pattern = bytes((i * 31 + seed) % 251 for i in range(4096))
    for at in range(0, size, 4096):
        n = min(4096, size - at)
        view[offset + at : offset + at + n] = pattern[:n]


# ---- roles ---------------------------------------------------------------


def setup_store(port, segment_mb, master):
    from mooncake.store import MooncakeDistributedStore

    store = MooncakeDistributedStore()
    rc = store.setup(
        f"127.0.0.1:{port}",
        "P2PHANDSHAKE",
        segment_mb << 20,
        64 << 20,
        "tcp",
        "",
        master,
    )
    if rc != 0:
        raise SystemExit(f"setup failed: {rc}")
    return store


def endpoint_of(store, key):
    replicas = store.get_replica_desc(key)
    if not replicas:
        return None
    return replicas[0].get_memory_descriptor().buffer_descriptor.transport_endpoint


def own_endpoint(store, segment):
    """The transfer engine endpoint replicas in `segment` carry.

    A segment is named by the client's local_hostname; its replicas name the
    transfer engine's own address, which with P2PHANDSHAKE has another port.
    """
    from mooncake.store import ReplicateConfig

    probe = mmap.mmap(-1, 4096)
    ptr = ctypes.addressof(ctypes.c_char.from_buffer(probe))
    assert store.register_buffer(ptr, 4096) == 0
    config = ReplicateConfig()
    config.replica_num = 1
    config.preferred_segments = [segment]
    key = f"probe-{segment}"
    assert store.put_from(key, ptr, 4096, config) == 0
    return endpoint_of(store, key)


def role_owner(args):
    store = setup_store(args.te_port, args.segment_mb, args.master)
    name = store.get_hostname()
    print(f"READY {name} {own_endpoint(store, name)}", flush=True)
    sys.stdin.readline()  # until the driver closes it
    store.close()


def role_worker(args):
    from mooncake.store import ReplicateConfig

    store = setup_store(args.te_port, OWN_MB, args.master)
    own = store.get_hostname()
    own_ep = own_endpoint(store, own)
    size = OBJECTS * OBJECT
    out = mmap.mmap(-1, size)
    back = mmap.mmap(-1, size)
    out_ptr = ctypes.addressof(ctypes.c_char.from_buffer(out))
    back_ptr = ctypes.addressof(ctypes.c_char.from_buffer(back))
    assert store.register_buffer(out_ptr, size) == 0
    assert store.register_buffer(back_ptr, size) == 0
    seed = {"host": 1, "device": 2, "device-off": 3, "strict": 4}[args.mode]
    for i in range(OBJECTS):
        fill(out, i * OBJECT, OBJECT, seed + i)

    config = ReplicateConfig()
    config.replica_num = 1
    config.preferred_segments = [own, args.owner]
    keys = [f"{args.mode}-{i}" for i in range(OBJECTS)]
    put_rcs = [
        store.put_from(key, out_ptr + i * OBJECT, OBJECT, config)
        for i, key in enumerate(keys)
    ]
    where = [endpoint_of(store, key) for key in keys]
    tiers = []
    for endpoint in where:
        tiers.append(
            0 if endpoint == own_ep else 1 if endpoint == args.owner_endpoint else 9
        )

    get_ok = True
    for i, key in enumerate(keys):
        n = store.get_into(key, back_ptr + i * OBJECT, OBJECT)
        if n != OBJECT or back[i * OBJECT : (i + 1) * OBJECT] != out[
            i * OBJECT : (i + 1) * OBJECT
        ]:
            get_ok = False
    back[:] = b"\0" * size
    batch = store.batch_get_into(
        keys, [back_ptr + i * OBJECT for i in range(OBJECTS)], [OBJECT] * OBJECTS
    )
    batch_ok = list(batch) == [OBJECT] * OBJECTS and back[:] == out[:]

    # A peer whose relay cannot be reached.
    plain = ReplicateConfig()
    plain.replica_num = 1
    plain.preferred_segments = [args.plain]
    plain_keys = [f"{args.mode}-plain-{i}" for i in range(PLAIN_OBJECTS)]
    plain_rcs = [
        store.put_from(key, out_ptr + i * OBJECT, OBJECT, plain)
        for i, key in enumerate(plain_keys)
    ]
    plain_reads = []
    for i, key in enumerate(plain_keys):
        if plain_rcs[i] != 0:
            plain_reads.append(None)
            continue
        n = store.get_into(key, back_ptr + i * OBJECT, OBJECT)
        plain_reads.append(
            n == OBJECT
            and back[i * OBJECT : (i + 1) * OBJECT] == out[i * OBJECT : (i + 1) * OBJECT]
        )
    store.close()
    print(
        "RESULT "
        + json.dumps(
            {
                "mode": args.mode,
                "own": own,
                "own_endpoint": own_ep,
                "endpoints": sorted(set(str(e) for e in where)),
                "put_rcs": sorted(set(put_rcs)),
                "tiers": tiers,
                "get_ok": get_ok,
                "batch_ok": batch_ok,
                "plain_rcs": plain_rcs,
                "plain_reads": plain_reads,
            }
        ),
        flush=True,
    )


# ---- driver --------------------------------------------------------------

STOPPED = re.compile(
    r"Device relay stopped: relayed (\d+) ops / (\d+) bytes \((\d+) from device "
    r"buffers\), (\d+) fell back, (\d+) failed, (\d+) refused \(strict\); served "
    r"(\d+) requests / (\d+) bytes, rejected (\d+); retired (\d+) slots; bytes by "
    r"device:(.*)"
)


def relay_stats(log):
    found = STOPPED.findall(log)
    if not found:
        return None
    f = found[-1]
    devices = dict(
        (int(d), int(b)) for d, b in (x.split("=") for x in f[10].split())
    )
    keys = [
        "relayed_ops",
        "relayed_bytes",
        "device_source_ops",
        "fallback_ops",
        "failed_ops",
        "refused",
        "served_requests",
        "served_bytes",
        "rejected",
        "retired",
    ]
    stats = dict(zip(keys, (int(x) for x in f[:10])))
    stats["devices"] = devices
    return stats


def spawn(args, role, port, env, extra):
    cmd = [
        sys.executable,
        os.path.abspath(__file__),
        "--role",
        role,
        "--te-port",
        str(port),
        "--master",
        args.master_address,
    ] + extra
    return subprocess.Popen(
        cmd,
        env=env,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )


def read_ready(proc, timeout=120):
    """(segment name, transfer engine endpoint) of an owner."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        line = proc.stdout.readline()
        if not line:
            break
        if line.startswith("READY "):
            _, name, endpoint = line.split()
            return name, endpoint
    raise SystemExit(f"no READY from {proc.args}: {proc.stderr.read()[-3000:]}")


def check(results, name, ok, detail=""):
    results.append((name, bool(ok), detail))
    print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}", flush=True)


def driver(args):
    base = dict(os.environ)
    if args.pythonpath:
        base["PYTHONPATH"] = args.pythonpath
    base["GLOG_logtostderr"] = "1"
    base.pop("MC_MASTER_STRICT_PREFERRED_SEGMENTS", None)
    for name in list(base):
        if name.startswith("MC_STORE_DEVICE_RELAY_"):
            del base[name]
    logdir = args.logdir
    os.makedirs(logdir, exist_ok=True)

    master_port = free_port()
    args.master_address = f"127.0.0.1:{master_port}"
    master_env = dict(base, MC_MASTER_STRICT_PREFERRED_SEGMENTS="1")
    master_log = open(os.path.join(logdir, "master.log"), "w")
    # Free ports for everything the master listens on: on a shared host the
    # defaults may be taken.
    master = subprocess.Popen(
        [
            args.master,
            f"--port={master_port}",
            "--rpc_address=127.0.0.1",
            f"--metrics_port={free_port()}",
            f"--http_metadata_server_port={free_port()}",
        ],
        env=master_env,
        stdout=master_log,
        stderr=subprocess.STDOUT,
    )
    procs = [master]
    results = []
    try:
        if not wait_port(master_port):
            raise SystemExit("master did not come up")
        owner_relay = free_port()
        relay_env = {
            "MC_STORE_DEVICE_RELAY_SIZE_MB": "8",
            "MC_STORE_DEVICE_RELAY_SLOT_MB": "1",
            "MC_STORE_DEVICE_RELAY_HOST_STAGING": "2",
            "MC_STORE_DEVICE_RELAY_SAME_HOST": "1",
        }
        owner = spawn(
            args,
            "owner",
            free_port(),
            dict(base, **relay_env, MC_STORE_DEVICE_RELAY_PORT=str(owner_relay)),
            ["--segment-mb", str(OWNER_MB)],
        )
        procs.append(owner)
        owner_name, owner_ep = read_ready(owner)
        plain = spawn(args, "owner", free_port(), base, ["--segment-mb", str(PLAIN_MB)])
        procs.append(plain)
        plain_name, plain_ep = read_ready(plain)
        dead = free_port()
        print(
            f"owner {owner_name} (engine {owner_ep}) relay {owner_relay}; "
            f"plain {plain_name} (engine {plain_ep})",
            flush=True,
        )

        modes = {
            "host": {},
            # MC_STORE_DEVICE_RELAY_DEVICE_SOURCE is on by default.
            "device": {"MC_STORE_DEVICE_RELAY_SIM_DEVICE": "1"},
            "device-off": {
                "MC_STORE_DEVICE_RELAY_SIM_DEVICE": "1",
                "MC_STORE_DEVICE_RELAY_DEVICE_SOURCE": "0",
            },
            "strict": {"MC_STORE_DEVICE_RELAY_STRICT": "1"},
        }
        for mode, extra_env in modes.items():
            env = dict(
                base,
                **relay_env,
                **extra_env,
                MC_STORE_MEMCPY="1",
                # Keyed by the engine endpoints replicas carry.
                MC_STORE_DEVICE_RELAY_PEERS=(
                    f"{owner_ep}=127.0.0.1:{owner_relay},"
                    f"{plain_ep}=127.0.0.1:{dead}"
                ),
            )
            worker = spawn(
                args,
                "worker",
                free_port(),
                env,
                [
                    "--mode",
                    mode,
                    "--owner",
                    owner_name,
                    "--owner-endpoint",
                    owner_ep,
                    "--plain",
                    plain_name,
                ],
            )
            out, err = worker.communicate(timeout=600)
            with open(os.path.join(logdir, f"worker-{mode}.log"), "w") as f:
                f.write(out + "\n----- stderr -----\n" + err)
            result = None
            for line in out.splitlines():
                if line.startswith("RESULT "):
                    result = json.loads(line[len("RESULT ") :])
            stats = relay_stats(err)
            if result is None or stats is None:
                check(results, f"{mode}: worker ran", False, f"rc={worker.returncode}")
                continue
            print(f"{mode}: endpoints {result['endpoints']} own {result['own_endpoint']}", flush=True)
            tiers = result["tiers"]
            own_count = tiers.count(0)
            owner_count = tiers.count(1)
            check(results, f"{mode}: puts succeed", result["put_rcs"] == [0], result["put_rcs"])
            check(
                results,
                f"{mode}: own segment first, then the owner, nothing else",
                tiers == sorted(tiers) and 9 not in tiers and own_count > 0 and owner_count > 0,
                f"own={own_count} owner={owner_count}",
            )
            check(results, f"{mode}: get_into reads back", result["get_ok"])
            check(results, f"{mode}: mixed batch_get_into reads back", result["batch_ok"])
            relayed_min = 2 * owner_count + 1
            if mode == "host":
                check(results, "host: owner objects relayed", stats["relayed_ops"] >= relayed_min, stats)
                check(results, "host: no device-memory ops", stats["device_source_ops"] == 0)
                check(
                    results,
                    "host: rounds over both staging devices",
                    all(b > 0 for b in stats["devices"].values()),
                    stats["devices"],
                )
            elif mode == "device":
                check(results, "device: owner objects relayed", stats["relayed_ops"] >= relayed_min, stats)
                check(
                    results,
                    "device: every relayed op is a device-memory op",
                    stats["device_source_ops"] == stats["relayed_ops"],
                )
                # One at a time (the puts and gets of single objects) every
                # round stages on the buffer's device 1; only concurrent
                # batch reads spill to device 0 once device 1's slots are
                # all taken.
                check(
                    results,
                    "device: staged on the buffer's device first",
                    stats["devices"].get(1, 0) >= 2 * owner_count * OBJECT
                    and stats["devices"].get(1, 0) > stats["devices"].get(0, 0),
                    stats["devices"],
                )
            elif mode == "device-off":
                check(results, "device-off: nothing relayed", stats["relayed_ops"] == 0, stats)
            if mode == "strict":
                check(
                    results,
                    "strict: peer without a working relay refused",
                    all(rc != 0 for rc in result["plain_rcs"]),
                    result["plain_rcs"],
                )
                check(
                    results,
                    "strict: refusals counted, no fallback",
                    stats["refused"] >= PLAIN_OBJECTS and stats["fallback_ops"] == 0,
                    stats,
                )
            else:
                check(
                    results,
                    f"{mode}: peer without a working relay served by the engine",
                    result["plain_rcs"] == [0] * PLAIN_OBJECTS
                    and all(result["plain_reads"]),
                    f"{result['plain_rcs']} {result['plain_reads']}",
                )
                if mode == "host":
                    check(results, "host: one relay fallback for it", stats["fallback_ops"] == 1, stats)
    finally:
        # Closing an owner's stdin lets it close its store and log its relay.
        owner_err = ""
        for proc in procs[1:]:
            try:
                _, err = proc.communicate(timeout=60)
                owner_err += err
            except subprocess.TimeoutExpired:
                proc.kill()
        with open(os.path.join(logdir, "owners.log"), "w") as f:
            f.write(owner_err)
        master.terminate()
        try:
            master.wait(timeout=30)
        except subprocess.TimeoutExpired:
            master.kill()
    served = relay_stats(owner_err)
    if served is not None:
        check(results, "owner: served relay requests", served["served_requests"] > 0, served)
        check(results, "owner: rejected none", served["rejected"] == 0, served)
    failed = [name for name, ok, _ in results if not ok]
    print(f"{len(results) - len(failed)} passed, {len(failed)} failed", flush=True)
    return 1 if failed or not results else 0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--role", default="driver")
    parser.add_argument("--master", default="mooncake_master")
    parser.add_argument("--pythonpath", default="")
    parser.add_argument("--logdir", default="device_relay_cpu_check_logs")
    parser.add_argument("--te-port", type=int, default=0)
    parser.add_argument("--segment-mb", type=int, default=0)
    parser.add_argument("--mode", default="host")
    parser.add_argument("--owner", default="")
    parser.add_argument("--owner-endpoint", default="")
    parser.add_argument("--plain", default="")
    args = parser.parse_args()
    if args.role == "owner":
        role_owner(args)
    elif args.role == "worker":
        role_worker(args)
    else:
        sys.exit(driver(args))


if __name__ == "__main__":
    main()
