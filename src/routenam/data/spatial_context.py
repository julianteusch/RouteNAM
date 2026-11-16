from __future__ import annotations

import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd


OSM_GTFS_CONTEXT_FEATURE_NAMES = (
    "osm_road_length_km_per_km2",
    "osm_major_road_length_km_per_km2",
    "osm_local_road_length_km_per_km2",
    "osm_service_road_length_km_per_km2",
    "osm_cycleway_length_km_per_km2",
    "osm_footway_length_km_per_km2",
    "osm_intersection_density_per_km2",
    "osm_transit_stop_density_per_km2",
    "osm_food_poi_density_per_km2",
    "osm_retail_poi_density_per_km2",
    "osm_education_poi_density_per_km2",
    "osm_healthcare_poi_density_per_km2",
    "osm_leisure_tourism_poi_density_per_km2",
    "osm_parking_poi_density_per_km2",
    "gtfs_stop_density_per_km2",
    "gtfs_route_density_per_km2",
    "gtfs_stop_event_density_per_km2",
)

SPATIAL_GRAPH_CONTEXT_AGGREGATIONS = ("mean", "max")


@dataclass(frozen=True)
class SpatialContextResult:
    features: np.ndarray
    feature_names: tuple[str, ...]
    node_area_km2: np.ndarray
    source: str


def build_spatial_context_for_graph_data(
    data: dict[str, np.ndarray],
    *,
    gtfs_path: Path | None = None,
    gtfs_paths: Sequence[Path] | Path | None = None,
    include_osm: bool = True,
    include_gtfs: bool = True,
    point_buffer_m: float = 500.0,
    network_type: str = "all",
    allow_partial: bool = False,
) -> SpatialContextResult:
    gpd, _Point, _box = _require_geospatial()
    node_gdf = node_geometries_from_graph_data(data, point_buffer_m=point_buffer_m)
    node_gdf = node_gdf.reset_index(drop=True)
    metric_crs = node_gdf.estimate_utm_crs()
    if metric_crs is None:
        metric_crs = "EPSG:3857"
    metric_nodes = node_gdf.to_crs(metric_crs)
    areas_km2 = np.maximum(metric_nodes.geometry.area.to_numpy(np.float64) / 1_000_000.0, 1e-9)
    features = np.zeros((len(node_gdf), len(OSM_GTFS_CONTEXT_FEATURE_NAMES)), dtype=np.float32)
    source_parts: list[str] = []
    resolved_gtfs_paths = _normalize_gtfs_paths(gtfs_path=gtfs_path, gtfs_paths=gtfs_paths)

    if include_osm:
        try:
            osm = _fetch_osm_context(node_gdf, network_type=network_type)
            features[:, :14] = _compute_osm_features(metric_nodes, osm, areas_km2)
            source_parts.append("osm")
        except Exception as exc:
            if not allow_partial:
                raise
            source_parts.append(f"osm_failed:{type(exc).__name__}")

    if include_gtfs and resolved_gtfs_paths:
        try:
            gtfs = _load_gtfs_context(resolved_gtfs_paths, bounds=tuple(float(v) for v in node_gdf.total_bounds))
            features[:, 14:] = _compute_gtfs_features(metric_nodes, gtfs, areas_km2)
            source_parts.append("gtfs:" + ",".join(str(path) for path in resolved_gtfs_paths))
        except Exception as exc:
            if not allow_partial:
                raise
            source_parts.append(f"gtfs_failed:{type(exc).__name__}:{','.join(str(path) for path in resolved_gtfs_paths)}")
    elif include_gtfs:
        source_parts.append("gtfs:none")

    return SpatialContextResult(
        features=features.astype(np.float32, copy=False),
        feature_names=OSM_GTFS_CONTEXT_FEATURE_NAMES,
        node_area_km2=areas_km2.astype(np.float32, copy=False),
        source="+".join(source_parts) if source_parts else "none",
    )


def node_geometries_from_graph_data(data: dict[str, np.ndarray], *, point_buffer_m: float) -> Any:
    gpd, Point, box = _require_geospatial()
    if "lon_borders" in data and "lat_borders" in data and "node_rows" in data and "node_cols" in data:
        lon_borders = np.asarray(data["lon_borders"], dtype=np.float64)
        lat_borders = np.asarray(data["lat_borders"], dtype=np.float64)
        rows = np.asarray(data["node_rows"], dtype=np.int64)
        cols = np.asarray(data["node_cols"], dtype=np.int64)
        geometries = [
            box(
                float(lon_borders[col]),
                float(lat_borders[row]),
                float(lon_borders[col + 1]),
                float(lat_borders[row + 1]),
            )
            for row, col in zip(rows, cols)
        ]
        return gpd.GeoDataFrame({"node_index": np.arange(len(geometries), dtype=np.int32)}, geometry=geometries, crs="EPSG:4326")
    if "node_lons" in data and "node_lats" in data:
        lon = np.asarray(data["node_lons"], dtype=np.float64)
        lat = np.asarray(data["node_lats"], dtype=np.float64)
        points = gpd.GeoDataFrame(
            {"node_index": np.arange(lon.size, dtype=np.int32)},
            geometry=[Point(float(x), float(y)) for x, y in zip(lon, lat)],
            crs="EPSG:4326",
        )
        metric_crs = points.estimate_utm_crs() or "EPSG:3857"
        buffered = points.to_crs(metric_crs)
        buffered["geometry"] = buffered.geometry.buffer(float(point_buffer_m))
        return buffered.to_crs("EPSG:4326")
    raise ValueError("Graph artifact needs lon_borders/lat_borders/node_rows/node_cols or node_lons/node_lats")


def merge_spatial_context_into_data(
    data: dict[str, np.ndarray],
    result: SpatialContextResult,
    *,
    merge_node_context: bool = True,
    merge_graph_context: bool = True,
    replace_existing: bool = True,
    update_feature_names: Sequence[str] | None = None,
) -> dict[str, np.ndarray]:
    out = dict(data)
    spatial_features, spatial_names = _merge_named_matrix(
        out.get("spatial_context_features"),
        out.get("spatial_context_feature_names"),
        result.features,
        result.feature_names,
        replace_existing=replace_existing,
        update_feature_names=update_feature_names,
    )
    out["spatial_context_features"] = spatial_features
    out["spatial_context_feature_names"] = np.asarray(spatial_names)
    out["spatial_context_node_area_km2"] = result.node_area_km2
    previous_source = _scalar_string(out.get("spatial_context_source"))
    out["spatial_context_source"] = np.asarray(_append_source(previous_source, result.source))
    if merge_node_context:
        existing = out.get("node_context_features")
        existing_names = out.get("node_context_feature_names")
        if existing is None:
            out["node_context_features"] = spatial_features
            out["node_context_feature_names"] = np.asarray(spatial_names)
        else:
            existing = np.asarray(existing, dtype=np.float32)
            if existing.shape[0] != spatial_features.shape[0]:
                raise ValueError(
                    "Existing node_context_features row count does not match spatial context: "
                    f"{existing.shape[0]} vs {spatial_features.shape[0]}"
                )
            names = [str(name) for name in np.asarray(existing_names)] if existing_names is not None else [
                f"node_context_{idx}" for idx in range(existing.shape[1])
            ]
            merged_context, merged_names = _merge_named_matrix(
                existing,
                names,
                spatial_features,
                spatial_names,
                replace_existing=True,
                update_feature_names=update_feature_names,
            )
            out["node_context_features"] = merged_context
            out["node_context_feature_names"] = np.asarray(merged_names)
    graph_values, graph_names = spatial_context_graph_features(spatial_features, spatial_names)
    out["spatial_graph_context_features"] = graph_values
    out["spatial_graph_context_feature_names"] = np.asarray(graph_names)
    if merge_graph_context and "graph_level_features" in out:
        graph_level = np.asarray(out["graph_level_features"], dtype=np.float32)
        if graph_level.ndim != 2:
            raise ValueError(f"graph_level_features must be 2D, got {graph_level.shape}")
        repeated = np.broadcast_to(graph_values.reshape(1, -1), (graph_level.shape[0], graph_values.size)).astype(np.float32)
        graph_level_names = out.get("graph_level_feature_names")
        names = [str(name) for name in np.asarray(graph_level_names)] if graph_level_names is not None else [
            f"graph_level_{idx}" for idx in range(graph_level.shape[1])
        ]
        merged_graph, merged_graph_names = _merge_named_matrix(
            graph_level,
            names,
            repeated,
            graph_names,
            replace_existing=True,
            update_feature_names=None,
        )
        out["graph_level_features"] = merged_graph
        out["graph_level_feature_names"] = np.asarray(merged_graph_names)
    return out


def spatial_context_graph_features(
    features: np.ndarray,
    feature_names: Sequence[str],
) -> tuple[np.ndarray, tuple[str, ...]]:
    values = np.asarray(features, dtype=np.float32)
    if values.ndim != 2:
        raise ValueError(f"Spatial context features must be 2D, got {values.shape}")
    means = np.nanmean(values, axis=0)
    maxima = np.nanmax(values, axis=0)
    graph_values = np.concatenate([means, maxima]).astype(np.float32, copy=False)
    graph_names = tuple(
        f"graph_spatial_{aggregation}_{name}"
        for aggregation in SPATIAL_GRAPH_CONTEXT_AGGREGATIONS
        for name in feature_names
    )
    return graph_values, graph_names


def _fetch_osm_context(node_gdf, *, network_type: str):
    import osmnx as ox

    gpd, _Point, _box = _require_geospatial()
    metric_crs = node_gdf.estimate_utm_crs() or "EPSG:3857"
    scope_metric = node_gdf.to_crs(metric_crs).geometry.unary_union.convex_hull.buffer(1000.0)
    scope = gpd.GeoSeries([scope_metric], crs=metric_crs).to_crs("EPSG:4326").iloc[0]
    way_tags = _way_tags_for_network_type(network_type)
    ways = ox.features_from_polygon(scope, tags=way_tags)
    if ways.empty:
        edges = gpd.GeoDataFrame(geometry=[], crs="EPSG:4326")
    else:
        edges = ways[ways.geometry.geom_type.isin(["LineString", "MultiLineString"])].copy()
        if network_type == "drive" and "highway" in edges:
            edges = edges[edges["highway"].map(_is_drive_relevant)]
        elif network_type == "bike" and "highway" in edges:
            edges = edges[edges["highway"].map(_is_bike_relevant) | _cycleway_mask(edges)]
        elif network_type == "walk" and "highway" in edges:
            edges = edges[edges["highway"].map(_is_walk_relevant)]
        edges = edges.reset_index(drop=True)
    poi_tags = {
        "amenity": True,
        "shop": True,
        "tourism": True,
        "leisure": True,
        "public_transport": True,
        "railway": True,
        "highway": ["bus_stop"],
    }
    pois = ox.features_from_polygon(scope, tags=poi_tags)
    if pois.empty:
        pois = gpd.GeoDataFrame(geometry=[], crs="EPSG:4326")
    return {"edges": edges.reset_index(drop=True), "pois": pois.reset_index(drop=True)}


def _compute_osm_features(metric_nodes, osm: dict[str, Any], areas_km2: np.ndarray) -> np.ndarray:
    gpd, _Point, _box = _require_geospatial()
    metric_crs = metric_nodes.crs
    edges = osm["edges"]
    if edges.crs is None:
        edges = edges.set_crs("EPSG:4326")
    edges = edges.to_crs(metric_crs)
    pois = osm["pois"]
    if pois.crs is None:
        pois = pois.set_crs("EPSG:4326")
    pois = pois.to_crs(metric_crs)
    poi_points = _poi_points(pois, gpd, metric_crs)
    features = np.zeros((len(metric_nodes), 14), dtype=np.float32)
    edge_categories = {
        0: np.ones(len(edges), dtype=bool),
        1: edges["highway"].map(_is_major_road).to_numpy(bool) if "highway" in edges else np.zeros(len(edges), dtype=bool),
        2: edges["highway"].map(_is_local_road).to_numpy(bool) if "highway" in edges else np.zeros(len(edges), dtype=bool),
        3: edges["highway"].map(_is_service_road).to_numpy(bool) if "highway" in edges else np.zeros(len(edges), dtype=bool),
        4: _cycleway_mask(edges),
        5: edges["highway"].map(_is_footway).to_numpy(bool) if "highway" in edges else np.zeros(len(edges), dtype=bool),
    }
    edge_sindex = edges.sindex if not edges.empty else None
    poi_sindex = poi_points.sindex if not poi_points.empty else None
    for node_idx, geom in enumerate(metric_nodes.geometry):
        if edge_sindex is not None:
            edge_candidates = edges.iloc[edge_sindex.query(geom, predicate="intersects")]
        else:
            edge_candidates = edges
        edge_candidate_index = edge_candidates.index.to_numpy()
        for feature_idx, mask in edge_categories.items():
            local_mask = mask[edge_candidate_index] if edge_candidate_index.size else np.zeros(0, dtype=bool)
            features[node_idx, feature_idx] = _line_length_km_in_geometry(edge_candidates.loc[local_mask], geom) / areas_km2[node_idx]
        features[node_idx, 6] = _intersection_count(edge_candidates, geom) / areas_km2[node_idx]
        if poi_sindex is not None:
            contained = poi_points.iloc[poi_sindex.query(geom, predicate="contains")]
            features[node_idx, 7] = _poi_count(contained, _is_transit_poi) / areas_km2[node_idx]
            features[node_idx, 8] = _poi_count(contained, _is_food_poi) / areas_km2[node_idx]
            features[node_idx, 9] = _poi_count(contained, _is_retail_poi) / areas_km2[node_idx]
            features[node_idx, 10] = _poi_count(contained, _is_education_poi) / areas_km2[node_idx]
            features[node_idx, 11] = _poi_count(contained, _is_healthcare_poi) / areas_km2[node_idx]
            features[node_idx, 12] = _poi_count(contained, _is_leisure_tourism_poi) / areas_km2[node_idx]
            features[node_idx, 13] = _poi_count(contained, _is_parking_poi) / areas_km2[node_idx]
    return np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def _compute_gtfs_features(metric_nodes, gtfs: Any, areas_km2: np.ndarray) -> np.ndarray:
    if gtfs.empty:
        return np.zeros((len(metric_nodes), 3), dtype=np.float32)
    gtfs = gtfs.to_crs(metric_nodes.crs)
    features = np.zeros((len(metric_nodes), 3), dtype=np.float32)
    gtfs_sindex = gtfs.sindex
    for node_idx, geom in enumerate(metric_nodes.geometry):
        contained = gtfs.iloc[gtfs_sindex.query(geom, predicate="contains")]
        features[node_idx, 0] = float(len(contained)) / areas_km2[node_idx]
        features[node_idx, 1] = float(contained["route_count"].sum()) / areas_km2[node_idx]
        features[node_idx, 2] = float(contained["stop_event_count"].sum()) / areas_km2[node_idx]
    return np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def _normalize_gtfs_paths(
    *,
    gtfs_path: Path | None,
    gtfs_paths: Sequence[Path] | Path | None,
) -> tuple[Path, ...]:
    paths: list[Path] = []
    if gtfs_path is not None:
        paths.append(Path(gtfs_path))
    if gtfs_paths is not None:
        if isinstance(gtfs_paths, (str, Path)):
            paths.append(Path(gtfs_paths))
        else:
            paths.extend(Path(path) for path in gtfs_paths)
    deduped: list[Path] = []
    seen: set[Path] = set()
    for path in paths:
        resolved = path.expanduser()
        key = resolved.resolve() if resolved.exists() else resolved
        if key in seen:
            continue
        seen.add(key)
        deduped.append(resolved)
    return tuple(deduped)


def _merge_named_matrix(
    existing_features: Any,
    existing_names: Any,
    new_features: np.ndarray,
    new_names: Sequence[str],
    *,
    replace_existing: bool,
    update_feature_names: Sequence[str] | None,
) -> tuple[np.ndarray, tuple[str, ...]]:
    new_features = np.asarray(new_features, dtype=np.float32)
    names_to_update = {str(name) for name in update_feature_names} if update_feature_names is not None else None
    if existing_features is None:
        if names_to_update is None:
            return new_features.astype(np.float32, copy=False), tuple(str(name) for name in new_names)
        keep_indices = [idx for idx, name in enumerate(new_names) if str(name) in names_to_update]
        return new_features[:, keep_indices].astype(np.float32, copy=False), tuple(str(new_names[idx]) for idx in keep_indices)

    merged = np.asarray(existing_features, dtype=np.float32)
    names = [str(name) for name in np.asarray(existing_names)] if existing_names is not None else [
        f"feature_{idx}" for idx in range(merged.shape[1])
    ]
    if merged.shape[0] != new_features.shape[0]:
        raise ValueError(f"Named matrix row count mismatch: {merged.shape[0]} vs {new_features.shape[0]}")
    name_to_idx = {name: idx for idx, name in enumerate(names)}
    append_values: list[np.ndarray] = []
    append_names: list[str] = []
    for idx, name in enumerate(str(name) for name in new_names):
        if names_to_update is not None and name not in names_to_update:
            continue
        if name in name_to_idx:
            if replace_existing:
                merged[:, name_to_idx[name]] = new_features[:, idx]
        else:
            append_values.append(new_features[:, idx : idx + 1])
            append_names.append(name)
    if append_values:
        merged = np.concatenate([merged, *append_values], axis=1).astype(np.float32, copy=False)
        names.extend(append_names)
    return merged.astype(np.float32, copy=False), tuple(names)


def _scalar_string(value: Any) -> str:
    if value is None:
        return ""
    array = np.asarray(value)
    if array.shape == ():
        return str(array.item())
    return str(value)


def _append_source(previous: str, current: str) -> str:
    if not previous:
        return current
    if current in previous.split("+"):
        return previous
    return f"{previous}+{current}"


def _load_gtfs_context(paths: Sequence[Path] | Path, *, bounds: tuple[float, float, float, float] | None = None):
    if isinstance(paths, (str, Path)):
        path_tuple = (Path(paths),)
    else:
        path_tuple = tuple(Path(path) for path in paths)
    frames = [_load_single_gtfs_context(path, bounds=bounds) for path in path_tuple]
    frames = [frame for frame in frames if not frame.empty]
    gpd, _Point, _box = _require_geospatial()
    if not frames:
        return gpd.GeoDataFrame(
            {"stop_id": [], "stop_lat": [], "stop_lon": [], "route_count": [], "stop_event_count": []},
            geometry=[],
            crs="EPSG:4326",
        )
    return pd.concat(frames, ignore_index=True)


def _load_single_gtfs_context(path: Path, *, bounds: tuple[float, float, float, float] | None = None):
    gpd, Point, _box = _require_geospatial()
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    with zipfile.ZipFile(path) as archive:
        stops = _read_gtfs_csv(archive, "stops.txt", usecols=["stop_id", "stop_lat", "stop_lon"])
        stops["stop_id"] = stops["stop_id"].astype(str)
        stops["stop_lat"] = pd.to_numeric(stops["stop_lat"], errors="coerce")
        stops["stop_lon"] = pd.to_numeric(stops["stop_lon"], errors="coerce")
        stops = stops.dropna(subset=["stop_lat", "stop_lon"])
        if bounds is not None:
            min_lon, min_lat, max_lon, max_lat = bounds
            stops = stops[
                (stops["stop_lon"] >= min_lon)
                & (stops["stop_lon"] <= max_lon)
                & (stops["stop_lat"] >= min_lat)
                & (stops["stop_lat"] <= max_lat)
            ].copy()
        stops["route_count"] = 0.0
        stops["stop_event_count"] = 0.0
        if not stops.empty and "trips.txt" in archive.namelist() and "stop_times.txt" in archive.namelist():
            trips = _read_gtfs_csv(archive, "trips.txt", usecols=["trip_id", "route_id"])
            trips["trip_id"] = trips["trip_id"].astype(str)
            trips["route_id"] = trips["route_id"].astype(str)
            stop_times = _read_filtered_stop_times(archive, stop_ids=set(stops["stop_id"]))
            enriched = stop_times.merge(trips, on="trip_id", how="left") if not stop_times.empty else stop_times
            route_count = enriched.groupby("stop_id")["route_id"].nunique() if "route_id" in enriched else pd.Series(dtype=np.float32)
            event_count = enriched.groupby("stop_id").size() if not enriched.empty else pd.Series(dtype=np.float32)
            stops["route_count"] = stops["stop_id"].map(route_count).fillna(0.0).astype(np.float32)
            stops["stop_event_count"] = stops["stop_id"].map(event_count).fillna(0.0).astype(np.float32)
    return gpd.GeoDataFrame(
        stops,
        geometry=[Point(float(lon), float(lat)) for lon, lat in zip(stops["stop_lon"], stops["stop_lat"])],
        crs="EPSG:4326",
    )


def _read_gtfs_csv(archive: zipfile.ZipFile, name: str, *, usecols: list[str]) -> pd.DataFrame:
    with archive.open(name) as handle:
        return pd.read_csv(handle, usecols=lambda col: col in usecols, dtype=str)


def _read_filtered_stop_times(
    archive: zipfile.ZipFile,
    *,
    stop_ids: set[str],
    chunksize: int = 1_000_000,
) -> pd.DataFrame:
    if not stop_ids:
        return pd.DataFrame(columns=["trip_id", "stop_id"])
    parts: list[pd.DataFrame] = []
    with archive.open("stop_times.txt") as handle:
        for chunk in pd.read_csv(
            handle,
            usecols=lambda col: col in {"trip_id", "stop_id"},
            dtype=str,
            chunksize=chunksize,
        ):
            chunk["stop_id"] = chunk["stop_id"].astype(str)
            filtered = chunk[chunk["stop_id"].isin(stop_ids)]
            if not filtered.empty:
                parts.append(filtered[["trip_id", "stop_id"]].copy())
    if not parts:
        return pd.DataFrame(columns=["trip_id", "stop_id"])
    return pd.concat(parts, ignore_index=True)


def _poi_points(pois, gpd, metric_crs):
    if pois.empty:
        return gpd.GeoDataFrame(geometry=[], crs=metric_crs)
    points = pois.copy()
    points["geometry"] = points.geometry.representative_point()
    return points


def _line_length_km_in_geometry(lines, geom) -> float:
    if lines.empty:
        return 0.0
    candidates = lines[lines.intersects(geom)]
    if candidates.empty:
        return 0.0
    return float(candidates.geometry.intersection(geom).length.sum() / 1000.0)


def _intersection_count(edges, geom) -> float:
    if edges.empty:
        return 0.0
    endpoints = []
    for line in edges[edges.intersects(geom)].geometry:
        if line.is_empty:
            continue
        boundary = line.boundary
        if hasattr(boundary, "geoms"):
            endpoints.extend(boundary.geoms)
    if not endpoints:
        return 0.0
    unique = {(round(point.x, 1), round(point.y, 1)) for point in endpoints if point.within(geom)}
    return float(len(unique))


def _as_set(value: Any) -> set[str]:
    if isinstance(value, (list, tuple, set)):
        return {str(item) for item in value}
    if pd.isna(value):
        return set()
    return {str(value)}


def _is_major_road(value: Any) -> bool:
    return bool(_as_set(value) & {"motorway", "trunk", "primary", "secondary", "tertiary"})


def _is_local_road(value: Any) -> bool:
    return bool(_as_set(value) & {"residential", "living_street", "unclassified"})


def _is_service_road(value: Any) -> bool:
    return bool(_as_set(value) & {"service"})


def _is_footway(value: Any) -> bool:
    return bool(_as_set(value) & {"footway", "pedestrian", "steps", "path"})


def _is_drive_relevant(value: Any) -> bool:
    return bool(
        _as_set(value)
        & {
            "motorway",
            "trunk",
            "primary",
            "secondary",
            "tertiary",
            "residential",
            "living_street",
            "unclassified",
            "service",
        }
    )


def _way_tags_for_network_type(network_type: str) -> dict[str, Any]:
    if network_type == "drive":
        return {
            "highway": [
                "motorway",
                "trunk",
                "primary",
                "secondary",
                "tertiary",
                "residential",
                "living_street",
                "unclassified",
                "service",
            ]
        }
    if network_type == "bike":
        return {
            "highway": [
                "cycleway",
                "path",
                "residential",
                "living_street",
                "unclassified",
                "service",
                "tertiary",
                "secondary",
                "primary",
            ],
            "cycleway": True,
            "bicycle": True,
        }
    if network_type == "walk":
        return {"highway": ["footway", "pedestrian", "steps", "path", "cycleway", "living_street", "service"]}
    return {"highway": True, "cycleway": True, "bicycle": True}


def _is_bike_relevant(value: Any) -> bool:
    return bool(
        _as_set(value)
        & {
            "cycleway",
            "path",
            "residential",
            "living_street",
            "unclassified",
            "service",
            "tertiary",
        }
    )


def _is_walk_relevant(value: Any) -> bool:
    return bool(
        _as_set(value)
        & {
            "footway",
            "pedestrian",
            "steps",
            "path",
            "cycleway",
            "residential",
            "living_street",
            "service",
        }
    )


def _cycleway_mask(edges) -> np.ndarray:
    if edges.empty:
        return np.zeros(0, dtype=bool)
    mask = edges["highway"].map(lambda value: bool(_as_set(value) & {"cycleway"})).to_numpy(bool) if "highway" in edges else np.zeros(len(edges), dtype=bool)
    for column in ("cycleway", "cycleway:left", "cycleway:right", "bicycle"):
        if column in edges:
            mask |= edges[column].notna().to_numpy(bool)
    return mask


def _poi_count(frame, predicate) -> float:
    if frame.empty:
        return 0.0
    return float(frame.apply(predicate, axis=1).sum())


def _is_transit_poi(row) -> bool:
    return _any_value(row, "public_transport", {"platform", "station", "stop_position"}) or _any_value(
        row,
        "railway",
        {"station", "halt", "tram_stop", "subway_entrance"},
    ) or _any_value(row, "highway", {"bus_stop"})


def _is_food_poi(row) -> bool:
    return _any_value(row, "amenity", {"restaurant", "cafe", "bar", "pub", "fast_food", "biergarten"})


def _is_retail_poi(row) -> bool:
    return bool(not pd.isna(row.get("shop"))) or _any_value(row, "amenity", {"marketplace"})


def _is_education_poi(row) -> bool:
    return _any_value(row, "amenity", {"school", "university", "college", "kindergarten", "library"})


def _is_healthcare_poi(row) -> bool:
    return _any_value(row, "amenity", {"hospital", "clinic", "doctors", "pharmacy", "dentist"})


def _is_leisure_tourism_poi(row) -> bool:
    return bool(not pd.isna(row.get("tourism"))) or bool(not pd.isna(row.get("leisure")))


def _is_parking_poi(row) -> bool:
    return _any_value(row, "amenity", {"parking", "bicycle_parking", "motorcycle_parking", "parking_space"})


def _any_value(row, column: str, values: set[str]) -> bool:
    value = row.get(column)
    return bool(_as_set(value) & values)


def _require_geospatial():
    try:
        import geopandas as gpd
        from shapely.geometry import Point, box
    except Exception as exc:  # pragma: no cover
        raise ImportError("Spatial context requires geopandas and shapely") from exc
    return gpd, Point, box
