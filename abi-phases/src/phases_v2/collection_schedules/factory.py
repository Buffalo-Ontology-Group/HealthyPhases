"""Wiring for the run cycle of collection schedules, as Dagster runs it."""

from __future__ import annotations

from phases_v2.collection_schedules.cycle import ScheduleCycle


def schedule_cycle(engine, instance=None) -> ScheduleCycle:
    """The run cycle on this engine's datasets.

    ``instance`` is the Dagster instance that tells lost runs; the refresh job
    does not need it.
    """
    from phases_v2.app.factory import app_service, schedule_searches
    from phases_v2.collection_schedules.adapters.secondary.AppSchedulePorts import (
        AppCollections,
        AppPipeline,
    )
    from phases_v2.collection_schedules.adapters.secondary.DagsterRunMonitor import (
        DagsterRunMonitor,
    )
    from phases_v2.collection_schedules.adapters.secondary.DatasetScheduleStore import (
        DatasetScheduleStore,
    )
    from phases_v2.collection_schedules.adapters.secondary.LocalDiskSpace import (
        LocalDiskSpace,
    )
    from phases_v2.datasets.row_store import DatasetRowStore
    from phases_v2.requests.factory import request_store

    configuration = engine.modules["phases_v2"].configuration
    service = app_service(engine, papers_root=configuration.papers_root)
    rows = DatasetRowStore(engine.services.dataset)
    return ScheduleCycle(
        DatasetScheduleStore(rows),
        schedule_searches(engine),
        AppCollections(service.resources),
        AppPipeline(service, request_store(engine), rows),
        DagsterRunMonitor(instance) if instance is not None else None,
        LocalDiskSpace(configuration.schedule_disk_path),
    )
