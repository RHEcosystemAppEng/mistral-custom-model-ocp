"""Shared helpers for configuration parsing, reports, and resource conditions."""

from datetime import datetime, timezone
import json
from pathlib import Path


def save_report(report_dir, namespace, data, prefix="serving"):
    """Write a timestamped report atomically so partial files are never left behind."""
    root = Path(report_dir)
    root.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc)
    path = root / f"{prefix}-{namespace}-{timestamp.strftime('%Y%m%dT%H%M%S%fZ')}.json"
    data = {"timestamp_utc": timestamp.isoformat(), "namespace": namespace, **data}
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(data, indent=2) + "\n")
    temporary.replace(path)
    return path
