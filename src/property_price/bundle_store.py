"""Model bundles stored in S3 as bundles/<version>.tar.gz, fetched to local disk on first use.

The deployed image carries the code only. Reading the 560 MB bundle from a container image on
Lambda took 17 to 67 seconds per new instance (the image is fetched lazily); the packed bundle
in S3 is in the same region, and the files are then read from local disk.
"""

from __future__ import annotations

import shutil
import tarfile
import tempfile
import time
from pathlib import Path


def fetch(bucket: str, version: str, dest: Path, client=None) -> tuple[Path, dict[str, float]]:
    """The bundle folder dest/<version>, downloading and unpacking it if it is not there yet.
    Returns the folder and the seconds spent downloading and unpacking (empty if already there).
    """
    target = dest / version
    if (target / "metadata.json").exists():
        return target, {}
    if client is None:
        import boto3  # only needed where bundles come from S3

        client = boto3.client("s3")
    dest.mkdir(parents=True, exist_ok=True)
    # Download and unpack into a private folder, then move the finished bundle into place in one
    # step, so an instance stopped part-way (for example by a timeout) never leaves a folder that
    # looks complete.
    work = Path(tempfile.mkdtemp(prefix=f".{version}.", dir=dest))
    try:
        packed = work / f"{version}.tar.gz"
        t0 = time.perf_counter()
        client.download_file(bucket, f"bundles/{version}.tar.gz", str(packed))
        t1 = time.perf_counter()
        with tarfile.open(packed, "r:gz") as tar:
            tar.extractall(work, filter="data")
        if not (work / version / "metadata.json").exists():
            raise FileNotFoundError(
                f"bundles/{version}.tar.gz did not contain {version}/metadata.json"
            )
        if target.exists():  # a folder left without its metadata by an older interrupted unpack
            shutil.rmtree(target)
        (work / version).replace(target)
        t2 = time.perf_counter()
    finally:
        shutil.rmtree(work, ignore_errors=True)
    return target, {"download": round(t1 - t0, 3), "unpack": round(t2 - t1, 3)}
