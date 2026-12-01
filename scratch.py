"""Calculate and save every job and service accessibility metric."""

from __future__ import annotations

import argparse
import logging
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING

from accessibility import (
    AccessibilityRequest,
    BatchExecutionConfig,
    JobSector,
    ServiceType,
    calculate_accessibility_for_agebs,
)

if TYPE_CHECKING:
    from collections.abc import Sequence


LOGGER = logging.getLogger(__name__)
PROJECT_ROOT = Path(__file__).resolve().parent
OUTPUT_PATH = PROJECT_ROOT / "scratch_accessibility_results.csv"
WORK_DIR = PROJECT_ROOT / ".accessibility-work"
JOB_SECTORS: list[JobSector] = [
    "all",
    "manufacture",
    "construction",
    "logistics",
    "commerce",
    "business_services",
    "care_education_health",
    "local_services",
]
SERVICES: list[ServiceType] = [
    "groceries",
    "pharmacies",
    "childcare",
    "primary_schools",
    "secondary_schools",
    "primary_healthcare",
    "hospitals",
    "public_parks",
]


def load_cvegeos(path: Path) -> list[str]:
    """Read one CVEGEO per nonblank line from a UTF-8 text file."""
    return [
        line.strip()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def main(argv: Sequence[str] | None = None) -> None:
    """Calculate every accessibility category and save one combined table."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "ageb_file",
        type=Path,
        help="UTF-8 text file containing one cvegeo per line",
    )
    parser.add_argument(
        "--work-dir",
        type=Path,
        default=WORK_DIR,
        help="persistent directory for resumable batches and graph inputs",
    )
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="ignore completed metric batch checkpoints",
    )
    parser.add_argument(
        "--refresh-network-cache",
        action="store_true",
        help="rebuild and replace cached road-network inputs",
    )
    arguments = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    cvegeos = load_cvegeos(arguments.ageb_file)
    LOGGER.info("Loaded %d requested AGEB codes", len(cvegeos))

    results = calculate_accessibility_for_agebs(
        cvegeos,
        AccessibilityRequest(
            year=2025,
            month=5,
            job_sector=JOB_SECTORS,
            service_type=SERVICES,
            include_public_transport=True,
        ),
        execution=BatchExecutionConfig(
            work_dir=arguments.work_dir,
            resume=not arguments.no_resume,
            refresh_network_cache=arguments.refresh_network_cache,
        ),
    )
    output = results.reset_index()
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=OUTPUT_PATH.parent,
        prefix=f".{OUTPUT_PATH.stem}-",
        suffix=".csv",
        delete=False,
    ) as temporary:
        temporary_path = Path(temporary.name)
        output.to_csv(temporary, index=False)
    try:
        temporary_path.replace(OUTPUT_PATH)
    finally:
        temporary_path.unlink(missing_ok=True)
    LOGGER.info(
        "Saved %d rows and %d metrics to %s",
        len(output),
        len(results.columns),
        OUTPUT_PATH,
    )


if __name__ == "__main__":
    main()
