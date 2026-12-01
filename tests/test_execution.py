"""Tests for bounded, resumable AGEB execution."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from shapely.geometry import box

from accessibility import execution


def agebs() -> gpd.GeoDataFrame:
    codes = [f"09{index:011d}" for index in range(6)]
    return gpd.GeoDataFrame(
        geometry=[
            box(0, 0, 1, 1),
            box(2, 0, 3, 1),
            box(20, 0, 21, 1),
            box(22, 0, 23, 1),
            box(40, 0, 41, 1),
            box(42, 0, 43, 1),
        ],
        index=pd.Index(codes, name="cvegeo"),
        crs=6372,
    )


def test_partition_agebs_is_compact_complete_and_deterministic() -> None:
    polygons = agebs()
    first = execution.partition_agebs(
        polygons,
        max_agebs=2,
        max_core_span_meters=5,
    )
    second = execution.partition_agebs(
        polygons,
        max_agebs=2,
        max_core_span_meters=5,
    )
    assert first == second
    assert [code for batch in first for code in batch] == polygons.index.tolist()
    assert all(len(batch) <= 2 for batch in first)


def test_checkpoint_round_trip_is_lossless(tmp_path: Path) -> None:
    frame = pd.DataFrame(
        {"first": [np.pi, 1 / 3], "second": [0.0, 10.0]},
        index=pd.Index(["09001", "09002"], name="cvegeo"),
    )
    path = tmp_path / "batch.npz"
    execution.save_checkpoint(path, frame)
    restored = execution.load_checkpoint(path)
    pd.testing.assert_frame_equal(restored, frame)


def test_memory_threshold_splits_and_completes_batch(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    polygons = agebs().iloc[:4]
    calls: list[list[str]] = []

    def run(
        request_path: Path,
        config: execution.BatchExecutionConfig,
    ) -> tuple[bool, int, int]:
        del config
        request = json.loads(request_path.read_text(encoding="utf-8"))
        codes = request["cvegeos"]
        calls.append(codes)
        if len(codes) > 2:
            return True, 28 * execution.GIB, -15
        frame = pd.DataFrame(
            {"metric": np.arange(len(codes), dtype=float)},
            index=pd.Index(codes, name="cvegeo"),
        )
        execution.save_checkpoint(Path(request["result_path"]), frame)
        return False, execution.GIB, 0

    monkeypatch.setattr(execution, "_run_worker", run)
    frames = execution.execute_batch_queue(
        [polygons.index.tolist()],
        polygons,
        {"cache_version": 1},
        tmp_path,
        execution.BatchExecutionConfig(work_dir=tmp_path),
    )
    result = pd.concat(frames)
    assert calls[0] == polygons.index.tolist()
    assert sorted(map(len, calls[1:])) == [2, 2]
    assert set(result.index) == set(polygons.index)


def test_corrupt_checkpoint_is_preserved_and_rejected(tmp_path: Path) -> None:
    path = tmp_path / "broken.npz"
    path.write_text("not an npz", encoding="utf-8")
    assert execution.resume_checkpoint(path, "fingerprint") is None
    assert not path.exists()
    assert list(tmp_path.glob("broken.corrupt-*.npz"))


@pytest.mark.parametrize(
    "kwargs",
    [
        {"memory_limit_gib": 4},
        {"routing_batch_size": 0},
        {"omp_threads": 0},
        {"initial_max_agebs": 0},
        {"initial_max_core_span_meters": 0},
    ],
)
def test_invalid_execution_configuration_fails(kwargs: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match=r"positive|exceed"):
        execution.BatchExecutionConfig(**kwargs)


def test_default_batch_prefers_one_nearby_metro_before_memory_splitting() -> None:
    config = execution.BatchExecutionConfig()
    assert config.initial_max_agebs == 10_000
    assert config.initial_max_core_span_meters == 100_000
    assert config.split_threshold_bytes == 28 * execution.GIB


def test_execution_cache_version_invalidates_old_topology_results() -> None:
    assert execution.EXECUTION_CACHE_VERSION == 5
