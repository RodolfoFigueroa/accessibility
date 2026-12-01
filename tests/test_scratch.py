"""Tests for the file-driven scratch entrypoint."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pandas as pd

import scratch

if TYPE_CHECKING:
    from pathlib import Path

    import pytest

    from accessibility import AccessibilityRequest


def test_load_cvegeos_trims_lines_and_ignores_blanks(tmp_path: Path) -> None:
    path = tmp_path / "agebs.txt"
    path.write_text(
        " 010010001001A \n\n190390001018A\n",
        encoding="utf-8",
    )
    assert scratch.load_cvegeos(path) == [
        "010010001001A",
        "190390001018A",
    ]


def test_main_combines_metrics_with_cvegeo_first(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    codes = ["010010001001A", "190390001018A"]
    path = tmp_path / "agebs.txt"
    path.write_text("\n".join(codes), encoding="utf-8")
    output = tmp_path / "results.csv"
    calls: list[list[str]] = []

    def combined(
        cvegeos: list[str], request: AccessibilityRequest, **kwargs: object
    ) -> pd.DataFrame:
        del kwargs
        assert request.include_public_transport
        calls.append(cvegeos)
        return pd.DataFrame(
            {
                "job_metric": [1.0, 2.0],
                "service_metric": [3.0, 4.0],
                "public_transport_accessibility_pct__walk_minutes=10": [
                    100.0,
                    float("nan"),
                ],
            },
            index=pd.Index(cvegeos, name="cvegeo"),
        )

    monkeypatch.setattr(scratch, "OUTPUT_PATH", output)
    monkeypatch.setattr(scratch, "calculate_accessibility_for_agebs", combined)
    scratch.main([str(path)])

    result = pd.read_csv(output, dtype={"cvegeo": str})
    assert result.columns.tolist() == [
        "cvegeo",
        "job_metric",
        "service_metric",
        "public_transport_accessibility_pct__walk_minutes=10",
    ]
    assert result["cvegeo"].tolist() == codes
    assert calls == [codes]
