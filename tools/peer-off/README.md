# tools/peer-off (`LD_PRELOAD` `zeDeviceCanAccessPeer` shim)

> **Status: NOT MEASURED** on live GPUs / third-party engines. Compile-tested and LD_PRELOAD-interposition smoke-tested on host only.

`peer_off.c` is a tiny, standalone `LD_PRELOAD` shared library that intercepts Level Zero's `zeDeviceCanAccessPeer()` and forces it to return `ZE_FALSE` for every pair of distinct devices (`hDevice != hPeerDevice`).

Its purpose is **testing third-party Level Zero / SYCL / oneCCL engines** on hosts where cross-root-complex PCIe P2P causes system resets (for example AMD EPYC hosts with switchless multi-GPU slots) to see whether those engines cleanly fall back to host-staged transfers when peer access reports unavailable.

**Do not use this shim for Xenithium itself.** Xenithium has native host-staged transport (`XEN_P2P_MODE=host` and `XEN_P2P_MODE=topo`; see [docs/transport.md](../../docs/transport.md)).

## Build

No Level Zero SDK or GPU headers are required:

```bash
gcc -shared -fPIC -O2 -Wall -Wextra -o libpeer_off.so tools/peer-off/peer_off.c
```

## Run

```bash
LD_PRELOAD="$PWD/libpeer_off.so" <target-command>
```

Set `XEN_PEER_OFF_LOG=1` to print the first 16 intercepted cross-device queries to `stderr` so you can verify the target process actually called the interposed symbol:

```bash
XEN_PEER_OFF_LOG=1 LD_PRELOAD="$PWD/libpeer_off.so" <target-command>
```

## Risks and Limitations

1. **False sense of safety if the runtime bypasses `zeDeviceCanAccessPeer`.**
   This shim only intercepts PLT/dynamic-linker calls to `zeDeviceCanAccessPeer`. It does **not** intercept:
   - `zeDeviceGetP2PProperties` / `zeDeviceGetP2PPropertiesExp`,
   - `zeContextMakeMemoryResident`, `zeMemGetIpcHandle`, `zeMemOpenIpcHandle`,
   - `zeCommandListAppendMemoryCopy` (direct peer copies), or
   - direct GPU kernel loads/stores to peer BAR pointers.
   Any engine that assumes peer access without checking `zeDeviceCanAccessPeer` (including Xenithium in default `XEN_P2P_MODE=peer` mode!) will still issue peer PCIe transactions.
2. **DDI / `dlopen` bypasses in Level Zero loaders.**
   Some runtimes and Unified Runtime (UR) adapters resolve Level Zero entry points through `zeGetDeviceProcAddrTable()` or internal driver DDI function pointers obtained after `zeInit()` rather than direct dynamic-linker calls to `zeDeviceCanAccessPeer`. Always run first with `XEN_PEER_OFF_LOG=1` — if no `[peer-off]` lines appear during multi-GPU initialization, the target did **not** hit this shim.
3. **Hard aborts, silent hangs, or crashes in engines without a host fallback.**
   Third-party engines that require P2P may abort during startup, fail to allocate cross-device collectives, or hang when `zeDeviceCanAccessPeer` returns `ZE_FALSE`. Test in a controlled session before relying on it for unattended serving.
4. **Performance drop and higher host RAM / PCIe traffic.**
   Forcing host-staged fallback in an engine that was not tuned for it can cause unbatched host bounce copies, higher host-memory footprint, or lower multi-GPU throughput.
5. **Process-wide `LD_PRELOAD` side effects.**
   `LD_PRELOAD` is inherited by child processes spawned from the target command unless cleared. Scope it strictly to the single test invocation, never export it globally in a shell profile or systemd environment.
6. **Same-device queries (`hDevice == hPeerDevice`).**
   The shim keeps `ZE_TRUE` when both handles are identical so `N x N` peer-matrix scans do not fail self-access checks. Multi-tile sub-devices sharing a root device still have distinct handles and will report `ZE_FALSE` to each other.
