#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import sys
import urllib.error
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC = PROJECT_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from routenam.data.gtfs_feeds import (  # noqa: E402
    GTFS_FEED_SOURCES,
    MissingGTFSAPIKey,
    download_gtfs_feed,
    selected_gtfs_sources,
    write_gtfs_manifest,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download static GTFS feeds used by graph spatial-context augmentation.")
    parser.add_argument("--output_dir", type=Path, default=PROJECT_ROOT / "data" / "gtfs" / "raw")
    parser.add_argument("--manifest_path", type=Path, default=None)
    parser.add_argument("--env_path", type=Path, default=PROJECT_ROOT / ".env")
    parser.add_argument("--feeds", nargs="*", default=None, help="Feed IDs to fetch. Defaults to all configured feeds.")
    parser.add_argument("--cities", nargs="*", default=None, help="Restrict to canonical dataset cities, e.g. WashingtonDC NewYork.")
    parser.add_argument("--force", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--include_api_key_feeds", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--dry_run", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--timeout_s", type=int, default=300)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    _load_env_file(args.env_path)
    sources = selected_gtfs_sources(
        feed_ids=args.feeds,
        cities=args.cities,
        include_api_key_feeds=bool(args.include_api_key_feeds),
    )
    if not sources:
        print("No GTFS feeds selected.", flush=True)
        return 0
    print("Selected GTFS feeds:", flush=True)
    for source in sources:
        print(f"- {source.feed_id}: {source.url}", flush=True)
    if args.dry_run:
        return 0

    records: list[dict[str, str]] = []
    failed = 0
    for source in sources:
        try:
            record = download_gtfs_feed(source, args.output_dir, force=bool(args.force), timeout_s=int(args.timeout_s))
            records.append(record)
            print(f"{record['status']}: {source.feed_id} -> {record['path']} ({record['bytes']} bytes)", flush=True)
        except MissingGTFSAPIKey as exc:
            failed += 1
            records.append(_failure_record(source, args.output_dir, status=f"missing_api_key:{exc}"))
            print(f"skip: {exc}", flush=True)
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, ValueError) as exc:
            failed += 1
            records.append(_failure_record(source, args.output_dir, status=f"failed:{type(exc).__name__}:{exc}"))
            print(f"failed: {source.feed_id}: {type(exc).__name__}: {exc}", flush=True)
    manifest_path = args.manifest_path or (args.output_dir / "gtfs_downloads.csv")
    write_gtfs_manifest(records, manifest_path)
    print(f"Wrote manifest: {manifest_path}", flush=True)
    print(f"Configured feeds: {len(GTFS_FEED_SOURCES)}; attempted: {len(sources)}; failed/skipped: {failed}", flush=True)
    return 0


def _failure_record(source, output_dir: Path, *, status: str) -> dict[str, str]:
    path = Path(output_dir) / source.filename
    return {
        "feed_id": source.feed_id,
        "label": source.label,
        "cities": ";".join(source.cities),
        "url": source.url,
        "doc_url": source.doc_url,
        "path": str(path),
        "status": status,
        "bytes": str(path.stat().st_size if path.exists() else 0),
        "downloaded_at_utc": "",
    }


def _load_env_file(path: Path) -> None:
    path = Path(path)
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        key, value = stripped.split("=", 1)
        key = key.strip().removeprefix("export ").strip()
        value = value.strip().strip("'").strip('"')
        if key and key not in os.environ:
            os.environ[key] = value


if __name__ == "__main__":
    raise SystemExit(main())
