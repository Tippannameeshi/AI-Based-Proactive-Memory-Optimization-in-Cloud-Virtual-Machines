"""
Applies memory resize decisions to a live libvirt domain.

Prediction -> Decision -> Safe memory actuation
"""

import time
import libvirt


MIN_MEMORY_KIB = 512 * 1024
MAX_MEMORY_KIB = 4096 * 1024
ALLOCATION_STEP_KIB = 64 * 1024
ACTUATION_CONVERGENCE_TIMEOUT_SECONDS = 5.0
ACTUATION_CONVERGENCE_POLL_SECONDS = 0.1


class Actuator:
    def __init__(self, dom, dry_run=False):
        self.dom = dom
        self.dry_run = dry_run

    def apply(self, action, delta_kib, current_memory_kib):
        """
        Apply a memory action.

        Parameters:
            action: increase / decrease / none
            delta_kib: memory change in KiB
            current_memory_kib: current VM memory target in KiB

        Returns:
            (success, new_memory_kib, message)
        """

        if type(current_memory_kib) is not int or type(delta_kib) is not int:
            return False, current_memory_kib, "memory allocation and delta must be integers"
        if action not in {"increase", "decrease", "none"}:
            return False, current_memory_kib, f"unsupported action: {action}"
        if action == "none":
            if delta_kib != 0:
                return False, current_memory_kib, "no-op action requires a zero memory delta"
            return True, current_memory_kib, "no-op"
        if delta_kib == 0:
            return False, current_memory_kib, "memory-changing action requires a non-zero delta"
        if (
            action == "increase" and delta_kib <= 0
            or action == "decrease" and delta_kib >= 0
        ):
            return False, current_memory_kib, "action and memory delta have inconsistent signs"
        if delta_kib % ALLOCATION_STEP_KIB:
            return False, current_memory_kib, "memory delta is not aligned to 64 MiB"

        # ----------------------------------------
        # DOMAIN SAFETY CHECK
        # ----------------------------------------
        try:
            if not self.dom.isActive():
                return False, current_memory_kib, "domain is not running"
        except libvirt.libvirtError as e:
            return (
                False,
                current_memory_kib,
                f"failed to check domain state: {e}"
            )

        # ----------------------------------------
        # CALCULATE NEW TARGET
        # ----------------------------------------
        requested_target = current_memory_kib + delta_kib

        # Get actual VM maximum memory from libvirt
        try:
            domain_info = self.dom.info()
        except libvirt.libvirtError as e:
            return False, current_memory_kib, f"failed to read domain memory: {e}"
        if len(domain_info) < 3:
            return False, current_memory_kib, "libvirt returned incomplete domain information"

        actual_current_kib = domain_info[2]
        vm_max_memory_kib = domain_info[1]
        if actual_current_kib != current_memory_kib:
            return (
                False,
                actual_current_kib,
                "current allocation changed since the action was planned",
            )
        if not isinstance(vm_max_memory_kib, int) or vm_max_memory_kib <= 0:
            return False, current_memory_kib, "libvirt returned an invalid domain maximum"

        safe_max_memory = min(MAX_MEMORY_KIB, vm_max_memory_kib)
        if requested_target < MIN_MEMORY_KIB:
            return False, current_memory_kib, "target is below the configured minimum"
        if requested_target > safe_max_memory:
            return False, current_memory_kib, "target exceeds the configured or domain maximum"
        if requested_target % ALLOCATION_STEP_KIB:
            return False, current_memory_kib, "target is not aligned to 64 MiB"
        new_target = requested_target

        # ----------------------------------------
        # CHECK WHETHER TARGET ACTUALLY CHANGED
        # ----------------------------------------
        if new_target == current_memory_kib:
            return (
                True,
                current_memory_kib,
                "target unchanged after safety guardrails"
            )

        # ----------------------------------------
        # DRY RUN
        # ----------------------------------------
        if self.dry_run:
            return (
                True,
                new_target,
                f"[DRY RUN] would set memory "
                f"{current_memory_kib} KiB -> {new_target} KiB"
            )

        # ----------------------------------------
        # REAL MEMORY CHANGE
        # ----------------------------------------
        try:
            self.dom.setMemory(new_target)
        except libvirt.libvirtError as e:
            return (
                False,
                current_memory_kib,
                f"libvirt memory change failed: {e}"
            )

        deadline = time.monotonic() + ACTUATION_CONVERGENCE_TIMEOUT_SECONDS
        actual_memory = current_memory_kib
        while True:
            try:
                updated_info = self.dom.info()
            except libvirt.libvirtError as e:
                return False, actual_memory, f"allocation readback failed: {e}"
            if len(updated_info) < 3:
                return (
                    False,
                    actual_memory,
                    "libvirt returned incomplete allocation verification data",
                )
            actual_memory = updated_info[2]
            if actual_memory == new_target:
                return (
                    True,
                    actual_memory,
                    f"memory change verified: "
                    f"{current_memory_kib} KiB -> {new_target} KiB",
                )
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return (
                    False,
                    actual_memory,
                    f"allocation verification mismatch: requested "
                    f"{new_target} KiB, observed {actual_memory} KiB",
                )
            time.sleep(min(ACTUATION_CONVERGENCE_POLL_SECONDS, remaining))
