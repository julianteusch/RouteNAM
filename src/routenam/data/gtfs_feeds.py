from __future__ import annotations

import csv
import os
import shutil
import urllib.parse
import urllib.request
import zipfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np


@dataclass(frozen=True)
class GTFSFeedSource:
    feed_id: str
    label: str
    url: str
    filename: str
    cities: tuple[str, ...]
    doc_url: str
    requires_api_key: bool = False
    api_key_env: str | None = None
    api_key_fallback_envs: tuple[str, ...] = ()
    api_key_header: str | None = None
    api_key_query_param: str | None = None


class MissingGTFSAPIKey(RuntimeError):
    pass


GTFS_FEED_SOURCES: tuple[GTFSFeedSource, ...] = (
    GTFSFeedSource(
        feed_id="cta_chicago",
        label="Chicago Transit Authority GTFS",
        url="https://www.transitchicago.com/downloads/sch_data/google_transit.zip",
        filename="cta_chicago_google_transit.zip",
        cities=("Chicago",),
        doc_url="https://www.transitchicago.com/developers/",
    ),
    GTFSFeedSource(
        feed_id="mta_nyc_subway",
        label="MTA NYC Subway GTFS",
        url="https://rrgtfsfeeds.s3.amazonaws.com/gtfs_subway.zip",
        filename="mta_nyc_subway.zip",
        cities=("NewYork",),
        doc_url="https://new.mta.info/developers",
    ),
    GTFSFeedSource(
        feed_id="mta_bronx_bus",
        label="MTA Bronx Bus GTFS",
        url="https://rrgtfsfeeds.s3.amazonaws.com/gtfs_bx.zip",
        filename="mta_bronx_bus.zip",
        cities=("NewYork",),
        doc_url="https://new.mta.info/developers",
    ),
    GTFSFeedSource(
        feed_id="mta_brooklyn_bus",
        label="MTA Brooklyn Bus GTFS",
        url="https://rrgtfsfeeds.s3.amazonaws.com/gtfs_b.zip",
        filename="mta_brooklyn_bus.zip",
        cities=("NewYork",),
        doc_url="https://new.mta.info/developers",
    ),
    GTFSFeedSource(
        feed_id="mta_manhattan_bus",
        label="MTA Manhattan Bus GTFS",
        url="https://rrgtfsfeeds.s3.amazonaws.com/gtfs_m.zip",
        filename="mta_manhattan_bus.zip",
        cities=("NewYork",),
        doc_url="https://new.mta.info/developers",
    ),
    GTFSFeedSource(
        feed_id="mta_queens_bus",
        label="MTA Queens Bus GTFS",
        url="https://rrgtfsfeeds.s3.amazonaws.com/gtfs_q.zip",
        filename="mta_queens_bus.zip",
        cities=("NewYork",),
        doc_url="https://new.mta.info/developers",
    ),
    GTFSFeedSource(
        feed_id="mta_staten_island_bus",
        label="MTA Staten Island Bus GTFS",
        url="https://rrgtfsfeeds.s3.amazonaws.com/gtfs_si.zip",
        filename="mta_staten_island_bus.zip",
        cities=("NewYork",),
        doc_url="https://new.mta.info/developers",
    ),
    GTFSFeedSource(
        feed_id="mta_bus_company",
        label="MTA Bus Company GTFS",
        url="https://rrgtfsfeeds.s3.amazonaws.com/gtfs_busco.zip",
        filename="mta_bus_company.zip",
        cities=("NewYork",),
        doc_url="https://new.mta.info/developers",
    ),
    GTFSFeedSource(
        feed_id="njtransit_bus",
        label="NJ Transit Bus GTFS",
        url="https://www.njtransit.com/bus_data.zip",
        filename="njtransit_bus.zip",
        cities=("JerseyCity",),
        doc_url="https://www.njtransit.com/developer-tools",
    ),
    GTFSFeedSource(
        feed_id="njtransit_rail",
        label="NJ Transit Rail GTFS",
        url="https://www.njtransit.com/rail_data.zip",
        filename="njtransit_rail.zip",
        cities=("JerseyCity",),
        doc_url="https://www.njtransit.com/developer-tools",
    ),
    GTFSFeedSource(
        feed_id="wmata_rail",
        label="WMATA Rail GTFS",
        url="https://api.wmata.com/gtfs/rail-gtfs-static.zip",
        filename="wmata_rail.zip",
        cities=("WashingtonDC",),
        doc_url="https://developer.wmata.com/",
        requires_api_key=True,
        api_key_env="WMATA_API_KEY",
        api_key_header="api_key",
        api_key_query_param="api_key",
    ),
    GTFSFeedSource(
        feed_id="wmata_bus",
        label="WMATA Bus GTFS",
        url="https://api.wmata.com/gtfs/bus-gtfs-static.zip",
        filename="wmata_bus.zip",
        cities=("WashingtonDC",),
        doc_url="https://developer.wmata.com/",
        requires_api_key=True,
        api_key_env="WMATA_API_KEY",
        api_key_header="api_key",
        api_key_query_param="api_key",
    ),
)


CITY_ALIASES = {
    "chicago": "Chicago",
    "jerseycity": "JerseyCity",
    "jersey": "JerseyCity",
    "newyork": "NewYork",
    "newyorkcity": "NewYork",
    "nyc": "NewYork",
    "washingtondc": "WashingtonDC",
    "washington": "WashingtonDC",
}


def canonical_city(value: str | Any) -> str:
    raw = str(value)
    key = "".join(char.lower() for char in raw if char.isalnum())
    return CITY_ALIASES.get(key, raw)


def gtfs_feed_sources_for_city(city: str) -> tuple[GTFSFeedSource, ...]:
    canonical = canonical_city(city)
    return tuple(source for source in GTFS_FEED_SOURCES if canonical in source.cities)


def gtfs_paths_for_city(city: str, raw_dir: Path) -> tuple[Path, ...]:
    raw_dir = Path(raw_dir)
    paths = [raw_dir / source.filename for source in gtfs_feed_sources_for_city(city)]
    return tuple(path for path in paths if path.exists() and zipfile.is_zipfile(path))


def infer_city_from_graph_data(data: dict[str, np.ndarray] | Any, path: Path | str | None = None) -> str | None:
    if _has_key(data, "city"):
        return canonical_city(_as_scalar_string(data["city"]))
    if path is None:
        return None
    name = Path(path).name
    lowered = name.lower()
    if lowered.startswith("metr_la"):
        return "LosAngeles"
    if lowered.startswith("pems_bay"):
        return "BayArea"
    first = name.split("_", 1)[0]
    city = canonical_city(first)
    return city if city != first or first in {source_city for source in GTFS_FEED_SOURCES for source_city in source.cities} else None


def selected_gtfs_sources(
    *,
    feed_ids: Iterable[str] | None = None,
    cities: Iterable[str] | None = None,
    include_api_key_feeds: bool = True,
) -> tuple[GTFSFeedSource, ...]:
    feeds = list(GTFS_FEED_SOURCES)
    if feed_ids:
        requested = set(feed_ids)
        unknown = requested - {source.feed_id for source in GTFS_FEED_SOURCES}
        if unknown:
            raise ValueError(f"Unknown GTFS feed IDs: {sorted(unknown)}")
        feeds = [source for source in feeds if source.feed_id in requested]
    if cities:
        requested_cities = {canonical_city(city) for city in cities}
        feeds = [source for source in feeds if requested_cities & set(source.cities)]
    if not include_api_key_feeds:
        feeds = [source for source in feeds if not source.requires_api_key]
    return tuple(feeds)


def download_gtfs_feed(
    source: GTFSFeedSource,
    output_dir: Path,
    *,
    force: bool = False,
    timeout_s: int = 300,
) -> dict[str, str]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / source.filename
    if path.exists() and not force and zipfile.is_zipfile(path):
        return _download_record(source, path, status="exists")

    request = _request_for_source(source)
    tmp_path = path.with_suffix(path.suffix + ".part")
    if tmp_path.exists():
        tmp_path.unlink()
    try:
        with urllib.request.urlopen(request, timeout=timeout_s) as response, tmp_path.open("wb") as handle:
            shutil.copyfileobj(response, handle)
        if not zipfile.is_zipfile(tmp_path):
            raise ValueError(f"Downloaded file is not a ZIP archive: {path}")
        tmp_path.replace(path)
        return _download_record(source, path, status="downloaded")
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise


def write_gtfs_manifest(records: Iterable[dict[str, str]], path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = list(records)
    fieldnames = [
        "feed_id",
        "label",
        "cities",
        "url",
        "doc_url",
        "path",
        "status",
        "bytes",
        "downloaded_at_utc",
    ]
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _request_for_source(source: GTFSFeedSource) -> urllib.request.Request:
    key = _api_key_for_source(source)
    if source.requires_api_key and not key:
        expected = [value for value in (source.api_key_env, *source.api_key_fallback_envs) if value]
        raise MissingGTFSAPIKey(f"{source.feed_id} requires one of {expected}")
    url = source.url
    headers = {"User-Agent": "nam-for-dm-gtfs-downloader/1.0"}
    if key and source.api_key_query_param:
        parts = urllib.parse.urlsplit(url)
        query = urllib.parse.parse_qsl(parts.query, keep_blank_values=True)
        query.append((source.api_key_query_param, key))
        url = urllib.parse.urlunsplit(parts._replace(query=urllib.parse.urlencode(query)))
    if key and source.api_key_header:
        headers[source.api_key_header] = key
    return urllib.request.Request(url, headers=headers)


def _api_key_for_source(source: GTFSFeedSource) -> str | None:
    env_names = [value for value in (source.api_key_env, *source.api_key_fallback_envs) if value]
    for env_name in env_names:
        value = os.environ.get(env_name)
        if value:
            return value
    return None


def _download_record(source: GTFSFeedSource, path: Path, *, status: str) -> dict[str, str]:
    return {
        "feed_id": source.feed_id,
        "label": source.label,
        "cities": ";".join(source.cities),
        "url": source.url,
        "doc_url": source.doc_url,
        "path": str(path),
        "status": status,
        "bytes": str(path.stat().st_size if path.exists() else 0),
        "downloaded_at_utc": datetime.now(timezone.utc).isoformat(),
    }


def _has_key(data: dict[str, np.ndarray] | Any, key: str) -> bool:
    if isinstance(data, dict):
        return key in data
    files = getattr(data, "files", None)
    return files is not None and key in files


def _as_scalar_string(value: Any) -> str:
    array = np.asarray(value)
    if array.shape == ():
        return str(array.item())
    return str(value)
