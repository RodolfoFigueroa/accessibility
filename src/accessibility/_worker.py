"""Internal child-process entry point for one accessibility core batch."""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path
from typing import Any, cast

from accessibility.execution import save_checkpoint, save_worker_error
from accessibility.metrics import (
    AccessibilityRequest,
    calculate_accessibility_for_ageb_batch,
)


def main() -> None:
    """Load one worker request, calculate it, and atomically checkpoint it."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    if len(sys.argv) != 2:
        message = "Usage: python -m accessibility._worker REQUEST.json"
        raise SystemExit(message)
    request = cast(
        "dict[str, Any]",
        json.loads(Path(sys.argv[1]).read_text(encoding="utf-8")),
    )
    network_cache_dir = Path(request["network_cache_dir"])
    try:
        result = calculate_accessibility_for_ageb_batch(
            cast("list[str]", request["cvegeos"]),
            AccessibilityRequest(**request["accessibility_request"]),
            osm_index=Path(request["osm_index"]) if "osm_index" in request else None,
            transit_path=Path(request["transit_index"])
            if "transit_index" in request
            else None,
            network_cache_dir=network_cache_dir,
            refresh_network_cache=bool(request["refresh_network_cache"]),
            routing_batch_size=int(request["routing_batch_size"]),
        )
    except Exception as error:
        save_worker_error(Path(request["error_path"]), error)
        raise
    save_checkpoint(Path(request["result_path"]), result)


if __name__ == "__main__":
    main()
