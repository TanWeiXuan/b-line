/*
 * Xenithium · optional LD_PRELOAD shim that forces Level Zero's
 * zeDeviceCanAccessPeer() to report ZE_FALSE for all distinct device pairs.
 *
 * Copyright 2026 nxtlvltech. Added for testing third-party Level Zero / SYCL
 * engines without GPU-to-GPU PCIe P2P (Apache-2.0; see LICENSE, NOTICE,
 * CHANGES.md).
 *
 * Build (no Level Zero headers required):
 *   gcc -shared -fPIC -O2 -Wall -Wextra -o libpeer_off.so peer_off.c
 *
 * Use:
 *   LD_PRELOAD=/path/to/libpeer_off.so <command>
 *   XEN_PEER_OFF_LOG=1 LD_PRELOAD=/path/to/libpeer_off.so <command>
 *
 * Note: for Xenithium itself, use XEN_P2P_MODE=host or XEN_P2P_MODE=topo
 * instead of this shim. See tools/peer-off/README.md for risks and limits.
 */

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

typedef struct _ze_device_handle_t *ze_device_handle_t;
typedef uint8_t ze_bool_t;
typedef int32_t ze_result_t;

enum {
    XEN_ZE_FALSE = 0,
    XEN_ZE_TRUE = 1,
    XEN_ZE_RESULT_SUCCESS = 0,
    XEN_ZE_RESULT_ERROR_INVALID_NULL_HANDLE = 0x78000005,   /* ze_api.h (loader 1.34 / NEO 26.44) */
    XEN_ZE_RESULT_ERROR_INVALID_NULL_POINTER = 0x78000007,
};

static int log_enabled(void) {
    const char *v = getenv("XEN_PEER_OFF_LOG");
    return v && v[0] != '\0' && !(v[0] == '0' && v[1] == '\0');
}

__attribute__((visibility("default")))
ze_result_t zeDeviceCanAccessPeer(ze_device_handle_t hDevice,
                                  ze_device_handle_t hPeerDevice,
                                  ze_bool_t *value) {
    static uint32_t logged_calls = 0;

    if (!hDevice || !hPeerDevice) {
        return XEN_ZE_RESULT_ERROR_INVALID_NULL_HANDLE;
    }
    if (!value) {
        return XEN_ZE_RESULT_ERROR_INVALID_NULL_POINTER;
    }

    /* Report false for every cross-device query; keep same-device queries true
     * to match Level Zero's contract for NxN device-matrix scans. */
    *value = (hDevice == hPeerDevice) ? XEN_ZE_TRUE : XEN_ZE_FALSE;

    if (hDevice != hPeerDevice && log_enabled()) {
        uint32_t n = __atomic_fetch_add(&logged_calls, 1u, __ATOMIC_RELAXED);
        if (n < 16u) {
            fprintf(stderr,
                    "[peer-off] zeDeviceCanAccessPeer(%p, %p) -> ZE_FALSE\n",
                    (void *)hDevice, (void *)hPeerDevice);
        } else if (n == 16u) {
            fprintf(stderr,
                    "[peer-off] further zeDeviceCanAccessPeer logs suppressed\n");
        }
    }

    return XEN_ZE_RESULT_SUCCESS;
}
