"""Download the Price Paid Data yearly files and record their size and SHA-256."""

from __future__ import annotations

import csv
import hashlib
import shutil
import urllib.request
from datetime import UTC, datetime
from pathlib import Path

from property_price.config import Settings

MANIFEST_FIELDS = ["file", "url", "bytes", "sha256", "downloaded_utc"]


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def download(settings: Settings, force: bool = False) -> list[dict]:
    settings.raw_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = settings.raw_dir / "manifest.csv"
    existing = {}
    if manifest_path.exists():
        with open(manifest_path, encoding="utf-8-sig", newline="") as f:
            existing = {row["file"]: row for row in csv.DictReader(f)}
    rows = []
    for year in settings.years:
        name = f"pp-{year}.csv"
        url = f"{settings.base_url}/{name}"
        target = settings.raw_dir / name
        if target.exists() and not force:
            row = existing.get(name) or {
                "file": name,
                "url": url,
                "bytes": str(target.stat().st_size),
                "sha256": sha256_of(target),
                "downloaded_utc": "",
            }
            print(f"kept {name} ({row['bytes']} bytes)")
        else:
            partial = target.with_suffix(".part")
            with urllib.request.urlopen(url, timeout=900) as response, open(partial, "wb") as out:
                shutil.copyfileobj(response, out, 1 << 20)
            partial.replace(target)
            row = {
                "file": name,
                "url": url,
                "bytes": str(target.stat().st_size),
                "sha256": sha256_of(target),
                "downloaded_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            }
            print(f"downloaded {name} ({row['bytes']} bytes)")
        rows.append(row)
    for path in (manifest_path, settings.outputs / "data_manifest.csv"):
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=MANIFEST_FIELDS)
            writer.writeheader()
            writer.writerows({k: r.get(k, "") for k in MANIFEST_FIELDS} for r in rows)
    return rows
