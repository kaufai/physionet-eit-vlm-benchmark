"""Resumable parallel downloader for PhysioNet respiratory-dataset v1.0.0 from AWS Open Data S3.

Uses the public S3 bucket https://physionet-open.s3.amazonaws.com without requiring AWS CLI or credentials.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable
from urllib.parse import quote

import requests
from tqdm import tqdm

BUCKET_URL = "https://physionet-open.s3.amazonaws.com"
PREFIX = "respiratory-dataset/1.0.0/"
S3_NS = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}


@dataclass(frozen=True)
class S3Object:
    key: str
    rel_path: str
    size: int


def list_dataset_objects(prefix: str = PREFIX, timeout: int = 30) -> list[S3Object]:
    """List all objects under the PhysioNet S3 prefix using ListObjectsV2."""
    objects: list[S3Object] = []
    continuation_token: str | None = None
    session = requests.Session()

    while True:
        params: dict[str, str] = {"list-type": "2", "prefix": prefix}
        if continuation_token:
            params["continuation-token"] = continuation_token
        resp = session.get(BUCKET_URL, params=params, timeout=timeout)
        resp.raise_for_status()
        root = ET.fromstring(resp.content)

        for elem in root.findall("s3:Contents", S3_NS):
            key = elem.findtext("s3:Key", default="", namespaces=S3_NS)
            size = int(elem.findtext("s3:Size", default="0", namespaces=S3_NS))
            if not key or key.endswith("/"):
                continue
            rel = key[len(prefix) :] if key.startswith(prefix) else key
            objects.append(S3Object(key=key, rel_path=rel, size=size))

        is_truncated = root.findtext("s3:IsTruncated", default="false", namespaces=S3_NS)
        if is_truncated.lower() == "true":
            continuation_token = root.findtext(
                "s3:NextContinuationToken", default=None, namespaces=S3_NS
            )
            if not continuation_token:
                break
        else:
            break

    return objects


def download_one(
    obj: S3Object,
    out_dir: Path,
    max_retries: int = 4,
    chunk_size: int = 1024 * 1024,
) -> tuple[str, str, int]:
    """Download a single S3 object with resume support and atomic rename."""
    dest = out_dir / obj.rel_path
    dest.parent.mkdir(parents=True, exist_ok=True)

    if dest.exists() and dest.stat().st_size == obj.size:
        return (obj.rel_path, "skipped", obj.size)

    part = dest.with_suffix(dest.suffix + ".part")
    url = f"{BUCKET_URL}/{quote(obj.key, safe='/')}"

    for attempt in range(1, max_retries + 1):
        try:
            existing = part.stat().st_size if part.exists() else 0
            headers = {}
            mode = "wb"
            if 0 < existing < obj.size:
                headers["Range"] = f"bytes={existing}-"
                mode = "ab"
            elif existing >= obj.size:
                existing = 0

            with requests.get(url, headers=headers, stream=True, timeout=(15, 120)) as r:
                if r.status_code == 416:
                    # Range not satisfiable: restart fresh
                    existing = 0
                    mode = "wb"
                    r.close()
                    with requests.get(url, stream=True, timeout=(15, 120)) as r2:
                        r2.raise_for_status()
                        with open(part, mode) as f:
                            for chunk in r2.iter_content(chunk_size=chunk_size):
                                if chunk:
                                    f.write(chunk)
                else:
                    r.raise_for_status()
                    if existing > 0 and r.status_code != 206:
                        mode = "wb"
                    with open(part, mode) as f:
                        for chunk in r.iter_content(chunk_size=chunk_size):
                            if chunk:
                                f.write(chunk)

            actual = part.stat().st_size
            if actual != obj.size:
                raise IOError(f"Size mismatch for {obj.rel_path}: got {actual}, expected {obj.size}")

            os.replace(part, dest)
            return (obj.rel_path, "downloaded", obj.size)
        except Exception as exc:
            if attempt == max_retries:
                raise RuntimeError(f"Failed downloading {obj.rel_path} after {max_retries} attempts: {exc}") from exc
            time.sleep(2.0 * attempt)

    raise RuntimeError(f"Unreachable for {obj.rel_path}")


def filter_objects(
    objects: Iterable[S3Object],
    include_eit: bool,
    eit_prefixes: list[str] | None,
) -> list[S3Object]:
    selected: list[S3Object] = []
    for obj in objects:
        is_eit = obj.rel_path.startswith("EIT_rawData/") or obj.rel_path.lower().endswith(".bin")
        if not is_eit:
            selected.append(obj)
        elif include_eit:
            if not eit_prefixes:
                selected.append(obj)
            else:
                fname = Path(obj.rel_path).name
                if any(fname.startswith(p) for p in eit_prefixes):
                    selected.append(obj)
    return selected


def main() -> None:
    parser = argparse.ArgumentParser(description="Download PhysioNet respiratory-dataset v1.0.0")
    parser.add_argument("--out-dir", type=Path, default=Path("data/raw"), help="Output directory")
    parser.add_argument("--workers", type=int, default=6, help="Parallel download threads")
    parser.add_argument("--no-eit", action="store_true", help="Skip EIT_rawData .bin files")
    parser.add_argument(
        "--eit-subjects",
        nargs="*",
        default=None,
        help="Optional subject prefixes for EIT_rawData (e.g. S01 S02)",
    )
    parser.add_argument("--list-only", action="store_true", help="Only print dataset manifest")
    args = parser.parse_args()

    print(f"Listing {BUCKET_URL}/{PREFIX} ...", flush=True)
    all_objects = list_dataset_objects()
    total_gb = sum(o.size for o in all_objects) / 1e9
    print(f"Found {len(all_objects)} files ({total_gb:.2f} GB total).", flush=True)

    selected = filter_objects(all_objects, include_eit=not args.no_eit, eit_prefixes=args.eit_subjects)
    sel_gb = sum(o.size for o in selected) / 1e9
    print(f"Selected {len(selected)} files ({sel_gb:.2f} GB).", flush=True)

    if args.list_only:
        for o in selected:
            print(f"  {o.size / 1e6:8.2f} MB  {o.rel_path}")
        return

    args.out_dir.mkdir(parents=True, exist_ok=True)
    # Sort smaller files first so metadata/Code/PQ finish immediately
    selected.sort(key=lambda o: o.size)

    downloaded = 0
    skipped = 0
    bytes_done = 0
    t0 = time.time()

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(download_one, o, args.out_dir): o for o in selected}
        with tqdm(total=len(selected), unit="file", desc="Downloading") as pbar:
            for fut in as_completed(futures):
                rel_path, status, size = fut.result()
                bytes_done += size
                if status == "downloaded":
                    downloaded += 1
                else:
                    skipped += 1
                pbar.update(1)
                pbar.set_postfix(dl=downloaded, skip=skipped, gb=f"{bytes_done/1e9:.2f}")

    elapsed = time.time() - t0
    print(
        f"Done in {elapsed:.1f}s: {downloaded} downloaded, {skipped} skipped, {bytes_done/1e9:.2f} GB verified.",
        flush=True,
    )


if __name__ == "__main__":
    main()
