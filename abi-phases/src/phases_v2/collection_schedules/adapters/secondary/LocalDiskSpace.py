"""Free disk space where the datastore lives, as the :class:`DiskSpace` port."""

from __future__ import annotations

import shutil
from pathlib import Path


class LocalDiskSpace:
    def __init__(self, path: str | Path) -> None:
        self._path = Path(path)

    def free_bytes(self) -> int:
        """Free bytes on the disk of ``path``, or of its nearest parent that exists.

        Raises ``OSError`` when no part of the path can be read.
        """
        path = self._path.absolute()
        while not path.exists() and path != path.parent:
            path = path.parent
        return shutil.disk_usage(path).free
