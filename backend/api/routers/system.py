import asyncio
import contextlib
import logging
import os
import sqlite3
import tempfile
import time
from collections.abc import Coroutine  # noqa: TC003
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse

from backend.api.deps import get_learning_store
from backend.api.models.system import (
    LogInfoResponse,
    StatusResponse,
    SystemHealthResponse,
    VersionResponse,
)
from backend.core.ha_client import (
    get_ha_bool,
    get_ha_entity_state,
    get_ha_sensor_float,
    get_ha_sensor_kw_normalized,
)
from backend.core.secrets import load_yaml
from backend.core.version import get_version as _get_git_version
from backend.learning.store import LearningStore

logger = logging.getLogger("darkstar.api.system")
router = APIRouter(tags=["system"])


def _get_learning_engine() -> Any:
    """Get the learning engine instance."""
    from backend.learning import get_learning_engine

    return get_learning_engine()


@router.get(
    "/api/version",
    summary="Get System Version",
    description="Returns the current version, commit hash, and build date.",
    response_model=VersionResponse,
)
async def get_version() -> VersionResponse:
    """Return the current system version."""
    return VersionResponse(version=_get_git_version())


@router.get(
    "/api/status",
    summary="Get System Status",
    description="Get instantaneous system status (SoC, Power Flow) in parallel.",
    response_model=StatusResponse,
)
async def get_system_status() -> StatusResponse:
    """Get instantaneous system status (SoC, Power Flow) using parallel async fetching."""
    config = load_yaml("config.yaml")
    sensors: dict[str, Any] = config.get("input_sensors", {})

    # Define keys to fetch
    keys = ["battery_soc", "pv_power", "load_power", "battery_power", "grid_power"]
    tasks: list[Coroutine[Any, Any, float | None]] = []
    for key in keys:
        eid = sensors.get(key)
        if eid:
            if key == "battery_soc":
                tasks.append(get_ha_sensor_float(str(eid)))
            else:
                tasks.append(get_ha_sensor_kw_normalized(str(eid)))
        else:
            tasks.append(asyncio.sleep(0, result=0.0))

    # Fetch EV states
    ev_configs: list[dict[str, Any]] = []
    if config.get("system", {}).get("has_ev_charger", False):
        for ev in cast("list[dict[str, Any]]", config.get("ev_chargers") or []):
            if ev.get("enabled", True):
                ev_configs.append(ev)

    for ev in ev_configs:
        sensor = ev.get("sensor")
        tasks.append(
            get_ha_sensor_kw_normalized(str(sensor)) if sensor else asyncio.sleep(0, result=0.0)
        )

        soc_sensor = ev.get("soc_sensor")
        tasks.append(
            get_ha_sensor_float(str(soc_sensor)) if soc_sensor else asyncio.sleep(0, result=None)
        )

        plug_sensor = ev.get("plug_sensor")
        tasks.append(
            get_ha_bool(str(plug_sensor)) if plug_sensor else asyncio.sleep(0, result=False)
        )

    results: list[Any] = await asyncio.gather(*tasks)

    soc = results[0] or 0.0
    pv_pow = results[1] or 0.0
    load_pow = results[2] or 0.0
    batt_pow = results[3] or 0.0
    grid_pow = results[4] or 0.0

    # Apply inversion if configured
    if sensors.get("grid_power_inverted", False):
        grid_pow = -grid_pow
    if sensors.get("battery_power_inverted", False):
        batt_pow = -batt_pow

    # Extract EV results
    ev_chargers: list[dict[str, Any]] = []
    base_idx = len(keys)
    total_ev_kw = 0.0
    any_plugged = False

    for i, ev in enumerate(ev_configs):
        idx = base_idx + i * 3
        kw = results[idx] or 0.0
        # If in Watts, convert to kW (best effort if HA provides numeric only, inputs.py float doesn't convert W to kW but ha_socket does)
        # Assuming inputs.py get_ha_sensor_float returns exact numeric value
        # But wait, ha_socket converts W to kW if unit_of_measurement is 'W'. Let's not duplicate that complexity unless needed.
        # Typically people set kW for EVs.
        ev_soc = results[idx + 1]
        plugged = results[idx + 2] or False

        # Home gate: only count an EV as a home load / plugged when the car is actually HOME.
        # Its plug/charge-cable sensor reads 'on' even when charging away (e.g. a Supercharger),
        # so without this an away car pollutes the live home power flow (ev_kw / ev_plugged_in).
        home_entity = ev.get("home_entity")
        if home_entity:
            home_states = {str(s).lower() for s in (ev.get("home_states") or ["home"])}
            hstate = await get_ha_entity_state(str(home_entity))
            if not (hstate and str(hstate.get("state", "")).lower() in home_states):
                plugged = False
                kw = 0.0

        ev_chargers.append(
            {
                "name": ev.get("name", f"EV {i + 1}"),
                "kw": round(kw, 3),
                "soc": round(ev_soc, 1) if ev_soc is not None else None,
                "plugged_in": plugged,
            }
        )
        total_ev_kw += kw
        if plugged:
            any_plugged = True

    return StatusResponse(
        status="online",
        mode="fastapi",
        rev="ARC1",
        soc_percent=round(soc, 1),
        pv_power_kw=round(pv_pow, 3),
        load_power_kw=round(load_pow, 3),
        battery_power_kw=round(batt_pow, 3),
        grid_power_kw=round(grid_pow, 3),
        ev_kw=round(total_ev_kw, 3),
        ev_plugged_in=any_plugged,
        ev_chargers=ev_chargers,
    )


@router.get(
    "/api/system/log-info",
    summary="Get Log File Info",
    description="Returns metadata about the main log file (size, date).",
    response_model=LogInfoResponse,
)
async def get_log_info() -> LogInfoResponse:
    """Return metadata about the main log file."""
    log_path = Path("data/darkstar.log")
    if not log_path.exists():
        return LogInfoResponse(filename="darkstar.log", size_bytes=0, last_modified="never")

    stats = log_path.stat()
    return LogInfoResponse(
        filename="darkstar.log",
        size_bytes=stats.st_size,
        last_modified=datetime.fromtimestamp(stats.st_mtime, tz=UTC).isoformat(),
    )


@router.get(
    "/api/system/logs",
    summary="Download Log File",
    description="Returns the main log file as a downloadable attachment.",
)
async def download_logs():
    """Download the main log file."""
    from fastapi.responses import FileResponse

    log_path = Path("data/darkstar.log")
    if not log_path.exists():
        raise HTTPException(status_code=404, detail="Log file not found")

    return FileResponse(path=log_path, filename="darkstar.log", media_type="text/plain")


@router.delete(
    "/api/system/logs",
    summary="Clear/Truncate Log File",
    description="Truncates the main log file to zero bytes.",
)
async def clear_logs():
    """Clear/Truncate the main log file."""
    log_path = Path("data/darkstar.log")
    try:
        if log_path.exists():
            with log_path.open("w") as f:
                f.truncate(0)
        return {"status": "ok", "message": "Logs cleared"}
    except Exception as e:
        logger.error(f"Failed to clear logs: {e}")
        raise HTTPException(status_code=500, detail=str(e)) from e


@router.get(
    "/api/system/health",
    summary="Get System Health",
    description="Returns comprehensive system health metrics (learning, database, planner).",
    response_model=SystemHealthResponse,
)
async def get_system_health() -> SystemHealthResponse:
    """Get comprehensive system health metrics."""
    from backend.api.models.system import (
        DatabaseHealth,
        ForecastHealth,
        LearningHealth,
        PlannerHealth,
        SystemHealthResponse,
        SystemMetrics,
    )
    from backend.health import get_forecast_status, get_load_forecast_status

    # 1. Learning Stats
    try:
        engine = _get_learning_engine()
        learning_stats = await engine.store.get_learning_stats()
        learning_health = LearningHealth(
            total_runs=learning_stats["total_runs"],
            status=learning_stats["status"],
            last_run=learning_stats["last_run"],
        )
    except Exception as e:
        logger.error(f"Error getting learning stats: {e}")
        learning_health = LearningHealth(total_runs=0, status="unknown", last_run=None)

    # 2. Database Stats
    try:
        engine = _get_learning_engine()
        db_stats = await engine.store.get_db_stats()
        database_health = DatabaseHealth(
            size_mb=db_stats["size_mb"],
            slot_plans_count=db_stats["slot_plans_count"],
            slot_observations_count=db_stats["slot_observations_count"],
            health=db_stats["health"],
        )
    except Exception as e:
        logger.error(f"Error getting DB stats: {e}")
        database_health = DatabaseHealth(
            size_mb=0.0, slot_plans_count=0, slot_observations_count=0, health="error"
        )

    # 3. Planner Stats — read the LIVE in-memory scheduler status (same source as
    # /api/scheduler/status). The old code read a data/scheduler_status.json file that is
    # never written, so this always reported "unknown" even while the scheduler ran fine.
    planner_health = PlannerHealth(last_run=None, status="unknown", next_scheduled=None)
    try:
        from backend.services.scheduler_service import scheduler_service

        s = scheduler_service.status
        planner_health = PlannerHealth(
            last_run=s.last_run_at.isoformat() if s.last_run_at else None,
            status=s.last_run_status or "unknown",
            next_scheduled=s.next_run_at.isoformat() if s.next_run_at else None,
        )
    except Exception as e:
        logger.error(f"Error getting planner stats: {e}")

    # 4. System Metrics
    uptime_hours = 0.0
    try:
        with Path("/proc/uptime").open() as f:
            uptime_seconds = float(f.readline().split()[0])
            uptime_hours = round(uptime_seconds / 3600, 1)
    except Exception:
        pass

    errors_24h = 0
    # Simple grep for ERROR in logs? Skipping for now to avoid perf issues, hardcode 0
    # or check log size changes.

    system_metrics = SystemMetrics(
        errors_24h=errors_24h, uptime_hours=uptime_hours, version=_get_git_version()
    )

    # 5. Forecast Health (REV F65 Phase 5d)
    pv_info = get_forecast_status()
    load_info = get_load_forecast_status()
    forecast_health = ForecastHealth(
        pv_status=pv_info.get("status", "ok"),
        load_status=load_info.get("status", "ok"),
        load_reason=load_info.get("reason", ""),
        load_tier=load_info.get("tier", ""),
    )

    return SystemHealthResponse(
        learning=learning_health,
        database=database_health,
        planner=planner_health,
        forecast=forecast_health,
        system=system_metrics,
    )


# ---------------------------------------------------------------------------
# Database snapshot (port of upstream c5264cb8, endpoint only - the diagnostics
# bundle and upstream's raw-config download were deliberately not taken).
# ---------------------------------------------------------------------------

_SNAPSHOT_PREFIX = ".db-snapshot-"
_SNAPSHOT_BUSY_TIMEOUT_S = 30.0
_SNAPSHOT_CHUNK = 1024 * 1024
# A snapshot whose stream never finished (client vanished before the first byte)
# must not lock the endpoint forever, nor leave its temp file behind for good.
_SNAPSHOT_STALE_S = 30 * 60
# monotonic start time of the snapshot in flight (backup + stream), or None.
_snapshot_started: float | None = None


def _remove_file(path: Path) -> None:
    with contextlib.suppress(OSError):
        path.unlink(missing_ok=True)


def _sweep_stale_snapshots(directory: Path) -> None:
    """Delete snapshot temp files an interrupted download left behind."""
    cutoff = time.time() - _SNAPSHOT_STALE_S
    with contextlib.suppress(OSError):
        for leftover in directory.glob(f"{_SNAPSHOT_PREFIX}*"):
            with contextlib.suppress(OSError):
                if leftover.stat().st_mtime < cutoff:
                    leftover.unlink()


def _snapshot_database_sync(db_path: Path) -> Path:
    """Copy the database with SQLite's online backup API into a temp file.

    Runs in a worker thread. The live DB is opened read-only and copied in ONE
    backup step, i.e. inside one read transaction: in WAL mode (LearningStore
    sets it) that never blocks the planner's writers, and unlike a paged backup
    it cannot be restarted over and over by concurrent writes. The result is a
    single self-contained file (journal_mode=DELETE); the caller deletes it.
    """
    if not db_path.is_file():
        raise FileNotFoundError(f"Database file not found: {db_path}")

    _sweep_stale_snapshots(db_path.parent)
    fd, name = tempfile.mkstemp(dir=db_path.parent, prefix=_SNAPSHOT_PREFIX, suffix=".db")
    os.close(fd)
    dest = Path(name)
    try:
        src = sqlite3.connect(
            f"{db_path.resolve().as_uri()}?mode=ro", uri=True, timeout=_SNAPSHOT_BUSY_TIMEOUT_S
        )
        try:
            dst = sqlite3.connect(dest)
            try:
                src.backup(dst)
                dst.execute("PRAGMA journal_mode=DELETE")
            finally:
                dst.close()
        finally:
            src.close()
    except BaseException:
        for suffix in ("", "-wal", "-shm", "-journal"):
            _remove_file(dest.with_name(dest.name + suffix))
        raise
    return dest


def _release_snapshot_slot() -> None:
    global _snapshot_started
    _snapshot_started = None


async def _stream_and_delete(path: Path):
    """Stream the snapshot, then delete it and free the slot (also on disconnect)."""
    try:
        with path.open("rb") as f:
            while chunk := await asyncio.to_thread(f.read, _SNAPSHOT_CHUNK):
                yield chunk
    finally:
        _remove_file(path)
        _release_snapshot_slot()


@router.get(
    "/api/system/db-snapshot",
    summary="Download Database Snapshot",
    description=(
        "Streams a transactionally consistent copy of planner_learning.db taken with "
        "SQLite's online backup API while Darkstar keeps running. One at a time (409)."
    ),
)
async def download_db_snapshot(
    store: LearningStore = Depends(get_learning_store),
) -> StreamingResponse:
    global _snapshot_started
    now = time.monotonic()
    if _snapshot_started is not None and now - _snapshot_started < _SNAPSHOT_STALE_S:
        raise HTTPException(status_code=409, detail="A database snapshot is already in progress")
    # No await between the check and this claim: atomic on the event loop.
    _snapshot_started = now

    try:
        snapshot = await asyncio.to_thread(_snapshot_database_sync, Path(store.db_path))
    except FileNotFoundError as e:
        _release_snapshot_slot()
        raise HTTPException(status_code=404, detail="Database file not found") from e
    except Exception as e:
        _release_snapshot_slot()
        logger.error(f"Database snapshot failed: {e}")
        raise HTTPException(status_code=500, detail=f"Database snapshot failed: {e}") from e
    except BaseException:  # cancelled while backing up: free the slot, keep cancelling
        _release_snapshot_slot()
        raise

    try:
        size = snapshot.stat().st_size
    except OSError:
        size = None
    stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    headers = {"Content-Disposition": f'attachment; filename="planner_learning-{stamp}.db"'}
    if size is not None:
        headers["Content-Length"] = str(size)
    return StreamingResponse(
        _stream_and_delete(snapshot), media_type="application/vnd.sqlite3", headers=headers
    )
