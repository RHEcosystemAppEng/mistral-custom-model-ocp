"""Shared helpers for configuration parsing, reports, and resource conditions."""

from datetime import datetime, timezone
import json
from pathlib import Path
import re


TIMEOUT = re.compile(r"[1-9][0-9]*s")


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


def timeout_seconds(value: object) -> int:
    """Parse a positive `<n>s` timeout, raising ValueError for anything else."""
    if not isinstance(value, str) or not TIMEOUT.fullmatch(value):
        raise ValueError("must be a positive number of seconds")
    return int(value[:-1])


def has_condition(resource, type_="Ready", status="True"):
    """Report whether a resource's status carries the given condition."""
    return any(item.get("type") == type_ and item.get("status") == status
               for item in resource.get("status", {}).get("conditions", []))
