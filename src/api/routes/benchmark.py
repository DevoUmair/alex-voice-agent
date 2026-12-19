import os
import json
import logging
from fastapi import APIRouter
from typing import List, Dict, Any, Optional

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api", tags=["benchmark"])
BENCHMARK_DIR = "benchmark_reports"


@router.get("/benchmark-reports")
async def list_benchmark_reports() -> List[Dict[str, Any]]:
    """Retrieve all saved session benchmark reports directly from the benchmark_reports folder."""
    if not os.path.exists(BENCHMARK_DIR):
        return []

    reports = []
    try:
        for filename in os.listdir(BENCHMARK_DIR):
            if filename.endswith(".json"):
                filepath = os.path.join(BENCHMARK_DIR, filename)
                try:
                    with open(filepath, "r", encoding="utf-8") as f:
                        data = json.load(f)
                        # Add nested "report" field if absent for client compatibility
                        if "report" not in data:
                            data["report"] = data.copy()
                        reports.append(data)
                except Exception as err:
                    logger.warning(f"Failed to load benchmark JSON report '{filename}': {err}")

        # Sort reports by created_at descending (newest first)
        reports.sort(key=lambda r: r.get("created_at", ""), reverse=True)
    except Exception as e:
        logger.error(f"Error scanning benchmark reports directory: {e}", exc_info=True)

    return reports


@router.get("/benchmark-reports/latest")
async def get_latest_report() -> Optional[Dict[str, Any]]:
    """Retrieve the most recent session benchmark report from the benchmark_reports folder."""
    reports = await list_benchmark_reports()
    return reports[0] if reports else None

