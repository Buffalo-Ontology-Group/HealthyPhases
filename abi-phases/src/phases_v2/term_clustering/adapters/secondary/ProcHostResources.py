"""Free memory and disk, read from Linux.

Free memory is ``MemAvailable`` in ``/proc/meminfo``: what a new process can
take without swap. In a container with a memory limit (cgroup v2), the room
left under the limit is used when it is smaller. Production has no limit, so
the API container sees the host's memory, which the Dagster container shares.

Free disk is ``shutil.disk_usage`` of ``path``: in production every container
writes to the host's one disk.

A value that cannot be read raises ``ResourcesUnreadable``: the check must not
let a run start on a guess.
"""

from __future__ import annotations

import shutil
from pathlib import Path


class ResourcesUnreadable(RuntimeError):
    """The free memory or disk cannot be read on this machine."""


class ProcHostResources:
    def __init__(
        self,
        path: str = ".",
        *,
        meminfo: str = "/proc/meminfo",
        cgroup: str = "/sys/fs/cgroup",
    ):
        self._path = path
        self._meminfo = Path(meminfo)
        self._cgroup = Path(cgroup)

    def free_memory(self) -> int:
        available = self._mem_available()
        limited = self._cgroup_room()
        return available if limited is None else min(available, limited)

    def free_disk(self) -> int:
        try:
            return shutil.disk_usage(self._path).free
        except OSError as error:
            raise ResourcesUnreadable(
                f"Could not read the free disk at {self._path}: {error}"
            ) from error

    def _mem_available(self) -> int:
        try:
            text = self._meminfo.read_text()
        except OSError as error:
            raise ResourcesUnreadable(
                f"Could not read the free memory from {self._meminfo}: {error}"
            ) from error
        for line in text.splitlines():
            name, _, value = line.partition(":")
            if name == "MemAvailable":
                parts = value.split()
                if parts and parts[0].isdigit():
                    unit = parts[1].lower() if len(parts) > 1 else "kb"
                    return int(parts[0]) * (1024 if unit == "kb" else 1)
        raise ResourcesUnreadable(f"{self._meminfo} has no MemAvailable line.")

    def _cgroup_room(self) -> int | None:
        """Bytes left under the container's memory limit; None with no limit."""
        try:
            limit = (self._cgroup / "memory.max").read_text().strip()
            used = (self._cgroup / "memory.current").read_text().strip()
        except OSError:
            return None
        if not limit.isdigit() or not used.isdigit():
            return None
        return max(int(limit) - int(used), 0)
