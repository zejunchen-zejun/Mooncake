# Tiered P/D Memory for Prefill Workers

Prefill workers of a P/D deployment can use, through Mooncake Store, more
memory than their own host: the host DRAM of the decode tray, and a slice of
the decode tray's GPU memory (HBM). The Store then holds what the workers'
HBM evicted (ATOM's `save_policy: lazy`), in tiers the operator orders. Every
hop is a GPU DMA or a GPU-to-GPU fabric (UALink) transfer; the network
interface carries no Store data.

This note describes the pieces on the Mooncake side, how to deploy them, and
what is and is not tested. It was written for a P/D deployment on 8x MI455X
(P and D on two trays of one UALink domain), but nothing in it is specific to
a model.

## Tiers and Their Paths

A prefill worker (P) names, per `put`, an ordered list of segments
(`ReplicateConfig.preferred_segments`). With strict placement on the master
(below), the replica goes to the first named segment that is mounted and has
room. Where it lands decides how it moves:

| Replica in | Path | Hops | Bound |
|---|---|---|---|
| The worker's own segment (P DRAM) | `LOCAL_MEMCPY`: the worker copies between its HBM and its segment on a non-blocking HIP stream | 1 GPU DMA | 56–60 GB/s per GPU, measured |
| A host segment of a D owner (D DRAM) | Device relay: P HBM → P staging slot (copy on the GPU) → UALink → D staging slot → D DRAM (D2H by the D owner) | 3 | D DRAM↔D HBM DMA, ~50 GB/s |
| A device segment of a D owner (D HBM) | Transfer Engine, `hip` transport: P HBM ↔ D HBM through the segment's fabric handle | 1 UALink hop | ~1 TB/s per GPU |

A batch whose replicas sit in several tiers is cut into one batch per path
(see [Batches](#batches)).

## Pieces

### Strict ordered placement (master)

`MC_MASTER_STRICT_PREFERRED_SEGMENTS=1` on `mooncake_master`. A request that
names preferred segments is placed in those segments only, tried in the
order named:

- a full segment passes the replica on to the next one;
- a named segment that is not mounted (its owner is not up yet, restarted, or
  died) or not serving is passed over in the same way;
- a segment not on the list is never used. Only when no named segment is
  mounted with room does the request fail, with `NO_AVAILABLE_HANDLE`.

Device segments are segments like any other here: the order is the list.
Requests that name no segment are placed as before. Without the variable
nothing changes. `preferred_segments` may now name more segments than
`replica_num` (the Python binding used to require equal lengths): the extra
names are further candidates, in order.

Implementation: `placement/replica_allocator.cpp`, `AllocateWithRanker`
(before the requester tiers and the single-segment shortcut, which would
otherwise place outside the list).

### Device memory through the relay (both sides)

The device relay (`device_relay.{h,cpp}`) moves host memory between two Store
clients through accelerator memory. The client starting a transfer may hold
its side in device memory, a KV cache in HBM
(`MC_STORE_DEVICE_RELAY_DEVICE_SOURCE`, on by default; georgelin's
mechanism, which `MC_STORE_DEVICE_RELAY_DEVICE_BUFFERS` is read as an older
name of):

```
get:  D DRAM -> D slot (H2D, by the D owner) -> UALink -> P slot -> P HBM (D2D)
put:  P HBM -> P slot (D2D) -> UALink -> D slot -> D DRAM (D2H, by the D owner)
```

Only the owner's side has to be host memory, and the owner side is
unchanged. A round stages on a slot of the GPU the buffer is on when one is
free, else on the next device in turn, so the copy into the slot stays on one
GPU. Host buffers keep their path, fencing and fallback exactly as before;
with `MC_STORE_DEVICE_RELAY_DEVICE_SOURCE=0` a device buffer is not relayed.
The relay counts the operations it moved for device memory
(`device_source_ops`, also in the `Device relay stopped: ...` line at
shutdown).

The relay never touches a device segment: owners serve only host-memory
regions, and requesters do not relay to a target inside a peer's device
buffer (a buffer published with a share handle), which the device transport
reaches directly.

### Strict relay (both sides)

Without more, what the relay does not take goes to the Transfer Engine:
a peer without a relay service, a peer that failed recently, device memory
with `DEVICE_SOURCE=0`, a transfer below `MC_STORE_DEVICE_RELAY_MIN_BYTES`,
and a relayed transfer the relay gave up on (its fallback). For host memory
of another host that means the network, under `protocol="hip"` through the
`tcp` transport.

`MC_STORE_DEVICE_RELAY_STRICT=1` closes that door: host memory of another
host goes through the relay or the transfer fails with
`UNAVAILABLE_IN_CURRENT_MODE` (-1011). The relay decides per transfer
(`DeviceRelay::route`):

| Target | Route |
|---|---|
| This client's own segment | unchanged (`LOCAL_MEMCPY`, or the engine) |
| Device memory of a peer (a device segment) | the Transfer Engine (`hip`, UALink) |
| A peer on the same host, without `SAME_HOST` | the Transfer Engine (loopback) |
| Host memory of another host | the relay, or refused |

A refused part fails its whole batch before any of it moves. Refusals are
counted by reason (`DeviceRelayStats::refused`: relay stopped, no peer relay,
peer suspended, device source, relay failed, other) and logged at most once
per reason every 10 s; the shutdown line gives the total. Strictness holds
even when the relay cannot start (no `hip` transport, no staging memory, a
bad setting): the client then keeps an unstarted relay that only refuses.
`MC_STORE_DEVICE_RELAY_MIN_BYTES` does not apply in strict mode.

### Device segments (D HBM owner)

`MC_STORE_SEGMENT_DEVICE=<ordinal>` on a client with `protocol="hip"` puts its
global segment in device memory of that GPU instead of host memory. The
memory comes from the `hip` transport's allocator
(`HipTransport::allocatePinnedLocalMemory`), which uses a fabric-exportable
VMM allocation when the device supports fabric handles (and
`MC_HIP_ALLOC_FABRIC` is not `0`), plain `hipMalloc` otherwise. Registration
publishes the fabric handle, so the other tray's GPUs open the segment over
UALink. Setup fails, rather than falling back to host memory, when the value
is not an ordinal, the protocol is not `hip`, or the device cannot provide
the memory.

Since a segment's name is its client's `local_hostname`, a D tray that lends
both DRAM and HBM runs them as separate clients (separate processes, or
separate `local_hostname`s), so that workers can order them.

### Batches

`TransferSubmitter::submit_batch` used to send a whole batch one way: all
local, or all through the relay, or else all through the Transfer Engine. A
tiered batch (own DRAM, D DRAM and D HBM in one `batch_get_into`) would then
go to the Transfer Engine as a whole, which with `protocol="hip"` cannot
reach a remote host segment. The batch is now cut by path: in-process
replicas are copied locally, relay-eligible ones go through the relay, the
rest through the Transfer Engine; the batch completes once all parts have,
with the first error any part reports. A batch on a single path is
submitted as before.

### Copies finish before their memory moves on

`hipMemcpy` can return before a device-to-device copy has finished, and
before the DMA of a copy from pageable host memory has. With four
concurrent HBM clients across trays this silently corrupted relayed reads
(georgelin, 9db615f1). The rule on every path here: a slot or buffer is
handed off, reused or reported done only after its copy has finished.

| Path | How the copy is waited for |
|---|---|
| `AcceleratorDevice::Copy` (HIP) | on its per-thread non-blocking stream, `hipStreamSynchronize` of that stream, also after a failed enqueue; the `hipMemcpy` paths (`MC_HIP_COPY_SYNC=1`, no stream) synchronize the null stream (9db615f1) |
| Relay staging (both sides, host or device memory) | `copyIn`/`copyOut` use `Copy`: the peer is asked only after the slot holds the bytes, a slot is released only after they left it |
| `LOCAL_MEMCPY` (`CopyAsync`) | the task waits for every device it enqueued on (`SynchronizeCopies`) before it completes, also after a failed copy or an exception; a stream counts as pending from before its enqueue |
| Tiered batch split | completes after every part has completed; a part that cannot be submitted waits for the parts already running |
| Device segments (Transfer Engine, `hip`) | slices complete on a `hipEvent` recorded after the copies (`HipTransport`, unchanged) |

`memcpy_copy_wait_test` shows the `LOCAL_MEMCPY` rule on the CPU with an
accelerator whose copies only happen when waited for (the exception case
completed with its copies still pending before the fix);
`DeviceRelayTest.SlotMovesOnOnlyAfterItsCopy` holds relay copies as if
still running and checks that nothing moves on meanwhile.

### CPU test mode

To run the relay without an accelerator:

| Variable | Meaning |
|---|---|
| `MC_STORE_DEVICE_RELAY_HOST_STAGING=<n>` | Stage in host memory on `n` simulated devices; the middle hop takes whatever transport the engine has (`tcp`) |
| `MC_STORE_DEVICE_RELAY_SIM_DEVICE=<id>` | Every buffer of the process counts as device memory of device `id`, to run the device-memory path |
| `MC_STORE_DEVICE_RELAY_PEERS=<endpoint or host>=<host>:<port>,...` | Relay endpoints of peers, since a host buffer names no relay in the segment descriptors. Keyed by the transfer engine endpoint replicas carry (with `P2PHANDSHAKE` its port is not the `local_hostname` port), or by host |
| `MC_STORE_DEVICE_RELAY_PORT=<port>` | Fixed port of the relay service (also usable outside the test mode) |

These are a test mode, not a transport: the bytes cross TCP loopback.

## Deployment (8x MI455X P + 8x MI455X D)

Master:

```bash
MC_MASTER_STRICT_PREFERRED_SEGMENTS=1 mooncake_master --port=50051 ...
```

D tray, DRAM owner (one process; more if one per NUMA node is wanted):

```bash
MC_STORE_DEVICE_RELAY_SIZE_MB=512      # staging per D GPU
MC_STORE_DEVICE_RELAY_SLOT_MB=16
MC_STORE_DEVICE_RELAY_STRICT=1
# MC_STORE_DEVICE_RELAY_DEVICES unset: stage on every D GPU, taken in turn
```

```python
store.setup("<d-host>:<port>", "P2PHANDSHAKE", dram_bytes, 0, "hip", "", master)
```

Its DRAM segment is page-locked (`hipHostRegister`, georgelin aef2902f): the
owner's slot↔DRAM copies run at a few GB/s from pageable memory. With the
relay on and `MC_STORE_PIN_MEMORY_MAX_BYTES` unset, `protocol="hip"`
segments are pinned without a limit; an explicit value bounds it, `0` turns
it off. The same holds for a worker's own segment.

D tray, HBM owner (one process per lending GPU, own port each):

```bash
MC_STORE_SEGMENT_DEVICE=<gpu>          # no relay variables needed, not pinned
```

```python
store.setup("<d-host>:<port_gpu>", "P2PHANDSHAKE", hbm_slice_bytes, 0, "hip", "", master)
```

P tray, each prefill worker:

```bash
MC_STORE_MEMCPY=1                      # own segment over GPU DMA
MC_STORE_DEVICE_RELAY_SIZE_MB=256
MC_STORE_DEVICE_RELAY_SLOT_MB=16
MC_STORE_DEVICE_RELAY_DEVICES=<this worker's GPU>
MC_STORE_DEVICE_RELAY_STRICT=1
# MC_STORE_DEVICE_RELAY_DEVICE_SOURCE is on by default: HBM is relayed as is
```

```python
config = ReplicateConfig()
config.replica_num = 1
config.preferred_segments = [d_hbm_i, own, d_dram]   # see the order below
store.batch_put_from(keys, ptrs, sizes, config)
```

The relay needs the `hip` transport on both sides, fabric sharing in the
build (`MC_HIP_HAS_FABRIC_HANDLE`) and both trays in one fabric domain.

### Recommended order

With the bandwidths above, per worker on GPU *i*:

1. **D HBM, a slice on D's GPU *i***: one UALink hop at ~1 TB/s, about 16x
   either DRAM tier. Pairing P GPU *i* with D GPU *i* spreads the load over
   all of D's links.
2. **The worker's own DRAM**: 56–60 GB/s, and it costs D nothing.
3. **D DRAM through the relay**: ~50 GB/s at best, and it uses D's DMA
   engines, staging slots and UALink.

Strict placement is first fit without migration: the first tier holds what
was spilled first until eviction frees it. If D's decode is sensitive to its
HBM capacity or bandwidth, or the UALink is busy with the P→D KV handoff at
the same time, swap the first two (`[own, d_hbm_i, d_dram]`); the order is
only the list each worker passes.

## Failure Behaviour

- A named segment that is not mounted is passed over (see above), so P may
  start before D's owners, and a D restart does not fail P's puts while P's
  own segment has room.
- A relayed transfer the relay gives up on is redone on the Transfer Engine
  after the owner is fenced, as before; device memory changes nothing there.
  With `MC_STORE_DEVICE_RELAY_STRICT=1` it fails instead
  (`UNAVAILABLE_IN_CURRENT_MODE`), and so does every transfer to host memory
  of another host the relay cannot take. Either way the peer is left alone
  for 30 s after a failure (in strict mode: refused for 30 s).
- A requester caches what it knows of a peer for 30 s: a device segment
  mounted by a peer later than that is relayed to (and refused, falling back)
  until the entry expires. D's owners should mount before P's traffic starts.

## Tests

CPU (a container from the gfx1250 image without GPU devices):

- `device_relay_test`: device memory (relayed by default, not with
  `device_source` off, mixed host/device pieces, slot on the buffer's
  device, busy device falls back to the turn), a slot moves on only after
  its copy, host staging with peers from the options, simulated devices,
  strict routes and refusals (relay gave up, no peer relay, suspended peer,
  stopped relay, device source; device memory of peers still direct;
  non-strict unchanged), configuration parsing (including the older
  variable name), device segment configuration, tiered batches (own + relay
  + device segment in one batch; a device-segment replica alone goes to the
  Transfer Engine; a refused part fails the batch before anything moves).
- `memcpy_copy_wait_test`: the local copy path waits for its device copies
  before completing, after success, a failed copy and an exception.
- `replica_allocator_test`: strict order, spill, segments not mounted (owner
  not up yet, coming up, going away), excluded and unknown names, the
  single-segment shortcut, non-strict unchanged.
- `mooncake-store/tests/device_relay_cpu_check.py`: master + D owner + a
  peer whose relay is unreachable + a P worker per mode (host buffers, device
  memory, device memory with `DEVICE_SOURCE=0`, strict), all over TCP
  loopback: placement order, read-back (single and mixed batch), relay
  counters, fallback or refusal.

Not run without a GPU: the HIP copies of the device-memory path, device
segment allocation and fabric export, the UALink hop, and the HIP transport
tests (`hip_transport_test`, `hip_stream_pool_test`, the device cases of
`hip_fabric_test`).

## Not Done

- The requester running the fabric hop itself (pull instead of the owner's
  push), which needs a stage/commit RPC with a slot lease and timeout.
- Moving bytes from the owner's slot straight into the requester's device
  buffer, skipping the requester's slot.
- Promotion or demotion between tiers.
