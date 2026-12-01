"""Bounded, resumable execution for CVEGEO accessibility requests."""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from accessibility import local_osm, transit_index
from accessibility.sources import MexicoDataSources, validate_cvegeos

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence

    import geopandas as gpd

    from accessibility.metrics import AccessibilityRequest

LOGGER = logging.getLogger(__name__)
EXECUTION_CACHE_VERSION = 5
DEFAULT_MEMORY_HEADROOM_GIB = 4.0
GIB = 1024**3


@dataclass(frozen=True, slots=True)
class BatchExecutionConfig:
    """Resource and checkpoint policy for a bounded AGEB execution."""

    work_dir: Path | None = None
    memory_limit_gib: float = 32.0
    routing_batch_size: int = 16
    omp_threads: int = 16
    initial_max_agebs: int = 10_000
    initial_max_core_span_meters: float = 100_000.0
    resume: bool = True
    refresh_network_cache: bool = False

    def __post_init__(self) -> None:
        numeric = (
            self.memory_limit_gib,
            self.initial_max_core_span_meters,
        )
        if not all(math.isfinite(item) and item > 0 for item in numeric):
            message = "Execution memory and spatial limits must be positive"
            raise ValueError(message)
        if self.memory_limit_gib <= DEFAULT_MEMORY_HEADROOM_GIB:
            message = "memory_limit_gib must exceed the 4 GiB safety headroom"
            raise ValueError(message)
        integer = (
            self.routing_batch_size,
            self.omp_threads,
            self.initial_max_agebs,
        )
        if any(isinstance(item, bool) or item <= 0 for item in integer):
            message = "Execution batch sizes and thread count must be positive integers"
            raise ValueError(message)

    @property
    def split_threshold_bytes(self) -> int:
        """Return the RSS threshold at which a worker is spatially split."""
        return int((self.memory_limit_gib - DEFAULT_MEMORY_HEADROOM_GIB) * GIB)


def execute_ageb_batches(
    cvegeos: list[str],
    request: AccessibilityRequest,
    *,
    execution: BatchExecutionConfig | None,
) -> pd.DataFrame:
    """Execute compact AGEB batches and restore the requested row order."""
    requested = validate_cvegeos(cvegeos)
    config = execution or BatchExecutionConfig()
    source = MexicoDataSources.from_environment()
    try:
        polygons = source.load_agebs(requested)
    finally:
        source.close()
    batches = partition_agebs(
        polygons,
        max_agebs=config.initial_max_agebs,
        max_core_span_meters=config.initial_max_core_span_meters,
    )
    work_dir = config.work_dir or local_osm.DEFAULT_WORK_DIR
    parameters = asdict(request)
    base_request: dict[str, Any] = {
        "cache_version": EXECUTION_CACHE_VERSION,
        "accessibility_request": parameters,
        "routing_batch_size": config.routing_batch_size,
    }
    if request.job_sector or request.service_type:
        base_request["osm_index"] = str(local_osm.prepare_index(work_dir))
    if request.include_public_transport:
        base_request["transit_index"] = str(transit_index.prepare_index(work_dir))
        base_request["transit_model_version"] = transit_index.MODEL_VERSION
        if (
            "osm_index" in base_request
            and Path(base_request["osm_index"]).stem.split("-")[-1]
            != Path(base_request["transit_index"]).stem.split("-")[-1]
        ):
            message = (
                "OSM snapshot changed between driving and walking index preparation"
            )
            raise RuntimeError(message)
    else:
        parameters.pop("include_public_transport")
    with _execution_workspace(config.work_dir) as workspace:
        frames = execute_batch_queue(
            batches,
            polygons,
            base_request,
            workspace,
            config,
        )
    if request.include_public_transport and any(
        transit_index.COLUMN not in frame for frame in frames
    ):
        message = "Batch execution omitted the public transport metric"
        raise RuntimeError(message)
    result = pd.concat(frames, axis="index", verify_integrity=True)
    if set(result.index) != set(requested):
        message = "Batch execution did not return every requested AGEB"
        raise RuntimeError(message)
    result = result.loc[requested]
    result.index.name = "cvegeo"
    strict = result
    if request.include_public_transport:
        percentages = result[transit_index.COLUMN].dropna()
        if not percentages.between(0, 100).all():
            message = "Invalid transit coverage percentage"
            raise ValueError(message)
        strict = result.drop(columns=transit_index.COLUMN)
    if not np.isfinite(strict.to_numpy()).all():
        message = "Nonfinite job or service result"
        raise ValueError(message)
    return result.astype("float64")


def partition_agebs(
    polygons: gpd.GeoDataFrame,
    *,
    max_agebs: int,
    max_core_span_meters: float,
) -> list[list[str]]:
    """Recursively partition AGEBs into deterministic, compact core groups."""
    if polygons.crs is None:
        message = "AGEB polygons must have a defined CRS"
        raise ValueError(message)
    if not polygons.index.is_unique:
        message = "AGEB polygon identifiers must be unique"
        raise ValueError(message)
    if max_agebs <= 0 or max_core_span_meters <= 0:
        message = "AGEB partition limits must be positive"
        raise ValueError(message)
    projected = polygons.to_crs(6372).copy()
    points = projected.geometry.representative_point()
    work = pd.DataFrame(
        {
            "cvegeo": projected.index.astype(str),
            "_order": np.arange(len(projected), dtype=np.int64),
            "_x": points.x.to_numpy(dtype=float),
            "_y": points.y.to_numpy(dtype=float),
        }
    )
    pending = [work]
    completed: list[pd.DataFrame] = []
    while pending:
        batch = pending.pop()
        x_span = float(batch["_x"].max() - batch["_x"].min())
        y_span = float(batch["_y"].max() - batch["_y"].min())
        if len(batch) <= max_agebs and max(x_span, y_span) <= max_core_span_meters:
            completed.append(batch)
            continue
        first, second = _bisect_partition(batch)
        pending.extend((second, first))
    completed.sort(key=lambda item: int(item["_order"].min()))
    return [
        item.sort_values("_order")["cvegeo"].astype(str).tolist() for item in completed
    ]


def _bisect_partition(batch: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    if len(batch) < 2:
        return batch, batch.iloc[0:0]
    x_span = float(batch["_x"].max() - batch["_x"].min())
    y_span = float(batch["_y"].max() - batch["_y"].min())
    axis = "_x" if x_span >= y_span else "_y"
    ordered = batch.sort_values([axis, "cvegeo"], kind="stable")
    midpoint = len(ordered) // 2
    return ordered.iloc[:midpoint].copy(), ordered.iloc[midpoint:].copy()


def execute_batch_queue(
    batches: Sequence[list[str]],
    polygons: gpd.GeoDataFrame,
    base_request: dict[str, Any],
    workspace: Path,
    config: BatchExecutionConfig,
) -> list[pd.DataFrame]:
    pending = list(reversed(batches))
    completed: list[pd.DataFrame] = []
    while pending:
        batch = pending.pop()
        request = {**base_request, "cvegeos": batch}
        fingerprint = _request_fingerprint(request)
        result_path = workspace / "results" / f"{fingerprint}.npz"
        if config.resume and not config.refresh_network_cache and result_path.exists():
            checkpoint = resume_checkpoint(result_path, fingerprint)
            if checkpoint is not None:
                completed.append(checkpoint)
                continue
        request_path = workspace / "requests" / f"{fingerprint}.json"
        error_path = workspace / "errors" / f"{fingerprint}.json"
        request_path.parent.mkdir(parents=True, exist_ok=True)
        result_path.parent.mkdir(parents=True, exist_ok=True)
        error_path.parent.mkdir(parents=True, exist_ok=True)
        worker_request = {
            **request,
            "result_path": str(result_path),
            "error_path": str(error_path),
            "network_cache_dir": str(workspace / "networks"),
            "refresh_network_cache": config.refresh_network_cache,
        }
        _write_json_atomic(request_path, worker_request)
        LOGGER.info(
            "Calculating batch %s with %d AGEBs",
            fingerprint[:12],
            len(batch),
        )
        error_path.unlink(missing_ok=True)
        exceeded, peak_rss, return_code = _run_worker(request_path, config)
        LOGGER.info(
            "Batch %s peak RSS %.2f GiB",
            fingerprint[:12],
            peak_rss / GIB,
        )
        if exceeded:
            if len(batch) == 1:
                message = (
                    f"AGEB {batch[0]} exceeded the {config.memory_limit_gib:g} GiB "
                    "worker memory budget"
                )
                raise MemoryError(message)
            split = _split_memory_batch(batch, polygons, config)
            pending.extend(reversed(split))
            continue
        if return_code != 0:
            details = _worker_error_message(error_path)
            message = (
                f"Accessibility worker exited with status {return_code}: {details}"
            )
            raise RuntimeError(message)
        completed.append(load_checkpoint(result_path))
    return completed


def resume_checkpoint(path: Path, fingerprint: str) -> pd.DataFrame | None:
    try:
        checkpoint = load_checkpoint(path)
    except (OSError, ValueError, KeyError, RuntimeError):
        corrupt = path.with_suffix(f".corrupt-{os.getpid()}.npz")
        path.replace(corrupt)
        LOGGER.warning("Ignoring corrupt batch checkpoint %s", path)
        return None
    LOGGER.info("Reusing completed accessibility batch %s", fingerprint[:12])
    return checkpoint


def _split_memory_batch(
    batch: list[str],
    polygons: gpd.GeoDataFrame,
    config: BatchExecutionConfig,
) -> list[list[str]]:
    subset = polygons.loc[batch]
    split = partition_agebs(
        subset,
        max_agebs=max(1, len(batch) // 2),
        max_core_span_meters=max(
            1.0,
            config.initial_max_core_span_meters / 2,
        ),
    )
    if len(split) >= 2:
        return split
    midpoint = len(batch) // 2
    return [batch[:midpoint], batch[midpoint:]]


def _run_worker(
    request_path: Path,
    config: BatchExecutionConfig,
) -> tuple[bool, int, int]:
    environment = os.environ.copy()
    environment["OMP_NUM_THREADS"] = str(config.omp_threads)
    process = subprocess.Popen(  # noqa: S603
        [sys.executable, "-m", "accessibility._worker", str(request_path)],
        env=environment,
    )
    peak_rss = 0
    exceeded = False
    while process.poll() is None:
        rss = _process_rss_bytes(process.pid)
        peak_rss = max(peak_rss, rss)
        if rss >= config.split_threshold_bytes:
            exceeded = True
            process.terminate()
            break
        time.sleep(0.25)
    return_code = process.wait()
    peak_rss = max(peak_rss, _process_rss_bytes(process.pid))
    if exceeded:
        return True, peak_rss, return_code
    return False, peak_rss, return_code


def _worker_error_message(path: Path) -> str:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return "worker did not provide error details"
    return str(value.get("message", "worker did not provide error details"))


def save_worker_error(path: Path, error: BaseException) -> None:
    """Write sanitized worker failure details for the parent coordinator."""
    _write_json_atomic(
        path,
        {
            "error_type": type(error).__name__,
            "message": str(error),
        },
    )


def _process_rss_bytes(pid: int) -> int:
    try:
        status = Path(f"/proc/{pid}/status").read_text(encoding="utf-8")
    except FileNotFoundError:
        return 0
    for line in status.splitlines():
        if line.startswith("VmRSS:"):
            return int(line.split()[1]) * 1024
    return 0


def _request_fingerprint(request: dict[str, Any]) -> str:
    encoded = json.dumps(request, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def save_checkpoint(path: Path, frame: pd.DataFrame) -> None:
    """Atomically save a lossless metric batch without pickle."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=path.parent,
        prefix=f".{path.stem}-",
        suffix=".npz",
        delete=False,
    ) as temporary:
        temporary_path = Path(temporary.name)
        np.savez(
            temporary,
            cvegeos=frame.index.astype(str).to_numpy(dtype=str),
            columns=np.asarray(frame.columns, dtype=str),
            values=frame.to_numpy(dtype=np.float64),
        )
    try:
        temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)


def load_checkpoint(path: Path) -> pd.DataFrame:
    """Load and validate a lossless metric checkpoint."""
    with np.load(path, allow_pickle=False) as checkpoint:
        cvegeos = checkpoint["cvegeos"].astype(str)
        columns = checkpoint["columns"].astype(str)
        values = checkpoint["values"].astype(np.float64, copy=False)
    if values.shape != (len(cvegeos), len(columns)):
        message = f"Invalid accessibility checkpoint shape: {path}"
        raise RuntimeError(message)
    return pd.DataFrame(
        values,
        index=pd.Index(cvegeos, name="cvegeo"),
        columns=columns,
    )


def _write_json_atomic(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=path.parent,
        prefix=f".{path.stem}-",
        suffix=".json",
        delete=False,
    ) as temporary:
        temporary_path = Path(temporary.name)
        json.dump(value, temporary, sort_keys=True)
    try:
        temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)


@contextmanager
def _execution_workspace(path: Path | None) -> Iterator[Path]:
    if path is not None:
        path.mkdir(parents=True, exist_ok=True)
        yield path
        return
    with tempfile.TemporaryDirectory(prefix="accessibility-") as temporary:
        yield Path(temporary)


def config_as_dict(config: BatchExecutionConfig) -> dict[str, Any]:
    """Return a JSON-compatible execution configuration for diagnostics."""
    values = asdict(config)
    if config.work_dir is not None:
        values["work_dir"] = str(config.work_dir)
    return values
