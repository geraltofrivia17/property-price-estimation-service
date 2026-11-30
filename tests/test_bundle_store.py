from __future__ import annotations

import json
import shutil
import tarfile
from pathlib import Path

import pytest

from property_price import bundle_store, service


class FakeS3:
    """Serves files from a folder as if it were a bucket; counts downloads."""

    def __init__(self, root: Path):
        self.root = root
        self.downloads: list[tuple[str, str]] = []

    def download_file(self, bucket: str, key: str, filename: str) -> None:
        self.downloads.append((bucket, key))
        shutil.copyfile(self.root / key, filename)


def _pack(root: Path, version: str, with_metadata: bool = True) -> None:
    folder = root / "src" / version
    folder.mkdir(parents=True)
    (folder / "point.txt").write_text("model")
    if with_metadata:
        (folder / "metadata.json").write_text(json.dumps({"version": version}))
    (root / "bundles").mkdir()
    with tarfile.open(root / "bundles" / f"{version}.tar.gz", "w:gz") as tar:
        tar.add(folder, arcname=version)


def test_fetch_downloads_once_and_unpacks(tmp_path):
    _pack(tmp_path, "2026-10-x")
    s3 = FakeS3(tmp_path)
    dest = tmp_path / "tmp"
    path, seconds = bundle_store.fetch("bucket", "2026-10-x", dest, client=s3)
    assert path == dest / "2026-10-x"
    assert (path / "metadata.json").exists() and (path / "point.txt").read_text() == "model"
    assert set(seconds) == {"download", "unpack"}
    assert s3.downloads == [("bucket", "bundles/2026-10-x.tar.gz")]
    assert not (dest / "2026-10-x.tar.gz").exists()
    # A second call in the same instance uses the unpacked folder.
    assert bundle_store.fetch("bucket", "2026-10-x", dest, client=s3) == (path, {})
    assert len(s3.downloads) == 1


def test_fetch_rejects_a_package_without_metadata(tmp_path):
    _pack(tmp_path, "2026-10-y", with_metadata=False)
    with pytest.raises(FileNotFoundError):
        bundle_store.fetch("bucket", "2026-10-y", tmp_path / "tmp", client=FakeS3(tmp_path))


def test_an_interrupted_unpack_is_not_mistaken_for_a_bundle(tmp_path, monkeypatch):
    _pack(tmp_path, "2026-10-z")
    s3 = FakeS3(tmp_path)
    dest = tmp_path / "tmp"
    real_extract = tarfile.TarFile.extractall

    def stops_part_way(self, path=".", members=None, *, numeric_owner=False, filter=None):
        for member in self:
            self.extract(member, path, filter=filter)
            if member.name.endswith("metadata.json"):
                raise OSError("stopped")

    monkeypatch.setattr(tarfile.TarFile, "extractall", stops_part_way)
    with pytest.raises(OSError):
        bundle_store.fetch("bucket", "2026-10-z", dest, client=s3)
    assert not (dest / "2026-10-z").exists()
    assert [p.name for p in dest.iterdir()] == []  # the private work folder is removed
    monkeypatch.setattr(tarfile.TarFile, "extractall", real_extract)
    path, seconds = bundle_store.fetch("bucket", "2026-10-z", dest, client=s3)
    assert (path / "point.txt").exists() and len(s3.downloads) == 2


def test_service_takes_the_bundle_from_s3_when_configured(tmp_path, monkeypatch):
    calls = []

    def fake_fetch(bucket, version, dest):
        calls.append((bucket, version, dest))
        return dest / version, {"download": 1.0, "unpack": 2.0}

    monkeypatch.setattr(bundle_store, "fetch", fake_fetch)
    monkeypatch.setenv("PROPERTY_PRICE_BUNDLE_BUCKET", "artifacts")
    monkeypatch.setenv("PROPERTY_PRICE_BUNDLE_VERSION", "2026-10-x")
    monkeypatch.setenv("PROPERTY_PRICE_BUNDLE_DIR", str(tmp_path))
    path, seconds = service.resolve_bundle(tmp_path)
    assert path == tmp_path / "2026-10-x" and seconds == {"download": 1.0, "unpack": 2.0}
    assert calls == [("artifacts", "2026-10-x", tmp_path)]
    # Without the S3 settings the local champion marker is used.
    monkeypatch.delenv("PROPERTY_PRICE_BUNDLE_BUCKET")
    monkeypatch.setenv("PROPERTY_PRICE_BUNDLE", str(tmp_path / "local"))
    assert service.resolve_bundle(tmp_path) == (tmp_path / "local", {})
