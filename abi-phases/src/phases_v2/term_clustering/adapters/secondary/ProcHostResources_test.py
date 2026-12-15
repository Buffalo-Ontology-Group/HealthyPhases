"""Free memory and disk, from files laid out as Linux has them."""

from __future__ import annotations

import pytest

from phases_v2.term_clustering.adapters.secondary.ProcHostResources import (
    ProcHostResources,
    ResourcesUnreadable,
)

MEMINFO = """MemTotal:       16162388 kB
MemFree:         4432640 kB
MemAvailable:   10348144 kB
Buffers:          123456 kB
"""


def _host(tmp_path, meminfo=MEMINFO, limit=None, used=None):
    (tmp_path / "meminfo").write_text(meminfo)
    cgroup = tmp_path / "cgroup"
    cgroup.mkdir()
    if limit is not None:
        (cgroup / "memory.max").write_text(f"{limit}\n")
        (cgroup / "memory.current").write_text(f"{used}\n")
    return ProcHostResources(
        str(tmp_path), meminfo=str(tmp_path / "meminfo"), cgroup=str(cgroup)
    )


def test_free_memory_is_mem_available(tmp_path):
    assert _host(tmp_path).free_memory() == 10348144 * 1024


def test_a_container_limit_without_a_number_is_no_limit(tmp_path):
    assert _host(tmp_path, limit="max", used=5).free_memory() == 10348144 * 1024


def test_the_room_under_a_smaller_container_limit_is_the_free_memory(tmp_path):
    host = _host(tmp_path, limit=4 * 1024**3, used=3 * 1024**3)

    assert host.free_memory() == 1024**3


def test_the_free_disk_is_read_at_the_path(tmp_path):
    assert _host(tmp_path).free_disk() > 0


@pytest.mark.parametrize("meminfo", ["MemTotal: 1 kB\n", "MemAvailable: lots\n"])
def test_memory_that_cannot_be_read_is_an_error_not_a_guess(tmp_path, meminfo):
    with pytest.raises(ResourcesUnreadable, match="MemAvailable"):
        _host(tmp_path, meminfo=meminfo).free_memory()


def test_missing_files_are_an_error(tmp_path):
    host = ProcHostResources(
        str(tmp_path / "nowhere"), meminfo=str(tmp_path / "nowhere")
    )

    with pytest.raises(ResourcesUnreadable, match="free memory"):
        host.free_memory()
    with pytest.raises(ResourcesUnreadable, match="free disk"):
        host.free_disk()


def test_the_real_machine_can_be_read():
    host = ProcHostResources()

    assert host.free_memory() > 0 and host.free_disk() > 0
