"""Prepare OSM land polygons as high-resolution candidate SVG files.

Converts OpenStreetMap land polygon data (from osmdata.openstreetmap.de) into
the tool's native SVG format, spatially joining with Natural Earth country
boundaries to assign human-readable names.

Download the source data first::

    curl -LO https://osmdata.openstreetmap.de/download/land-polygons-split-4326.zip
    unzip land-polygons-split-4326.zip

Install the ``[prep]`` extras::

    pip install -e .[prep]

Usage::

    python scripts/prep_candidates_osm.py \\
        data/_osm_download/land-polygons-split-4326/land_polygons.shp \\
        data/_ne_download/countries/ne_10m_admin_0_countries.shp \\
        data/candidates \\
        --min-area-km2 1 \\
        --min-points 50 \\
        --max-candidates 5000
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from geopandas import GeoDataFrame

_EQUAL_AREA_CRS = "ESRI:54009"
_KM2_PER_M2 = 1e-6
_NE_ENCODING = "cp1252"


@dataclass(frozen=True)
class OsmConfig:
    """Resolved inputs for one OSM preparation run."""

    osm_source: Path
    ne_source: Path
    out_dir: Path
    min_area_km2: float
    min_points: int
    max_points: int
    max_candidates: int


def main(argv: list[str] | None = None) -> int:
    """Parse arguments and write candidate SVG files. Returns an exit code."""
    args = _build_parser().parse_args(argv)
    config = OsmConfig(
        osm_source=Path(args.osm_source),
        ne_source=Path(args.ne_source),
        out_dir=Path(args.out_dir),
        min_area_km2=args.min_area_km2,
        min_points=args.min_points,
        max_points=args.max_points,
        max_candidates=args.max_candidates,
    )
    for path, label in [(config.osm_source, "OSM source"), (config.ne_source, "NE source")]:
        if not path.is_file():
            print(f"error: {label} not found: {path}", file=sys.stderr)
            return 2
    written = prepare(config)
    print(f"wrote {written} candidate polygons to {config.out_dir}")
    return 0 if written else 1


def prepare(config: OsmConfig) -> int:  # pragma: no cover
    """Load, filter, name, and write OSM land polygons. Returns the count."""
    import warnings

    warnings.filterwarnings("ignore")

    print("loading OSM land polygons...", flush=True)
    frame = _load_osm(config.osm_source, config.min_area_km2, config.min_points, config.max_points)
    print(f"  {len(frame)} polygons after area/point filter", flush=True)

    print("loading Natural Earth countries for naming...", flush=True)
    ne = _load_ne_countries(config.ne_source)

    print("spatial join (centroid -> country name)...", flush=True)
    frame = _assign_names(frame, ne)

    # Sort by area descending so largest/most-detailed shapes get low indices.
    frame = frame.sort_values("area_km2", ascending=False).reset_index(drop=True)
    if config.max_candidates > 0:
        frame = frame.head(config.max_candidates)
    print(f"  writing {len(frame)} candidates...", flush=True)

    config.out_dir.mkdir(parents=True, exist_ok=True)
    for index, row in frame.iterrows():
        _write_candidate(
            config.out_dir, str(row["name"]), int(str(index)),
            float(row["lon"]), float(row["lat"]), row.geometry,
        )
    return len(frame)


def _load_osm(source: Path, min_area_km2: float, min_points: int, max_points: int) -> GeoDataFrame:
    """Load and filter OSM land polygons, simplifying oversized ones."""
    import geopandas as gpd

    gdf = gpd.read_file(source).to_crs(_EQUAL_AREA_CRS)
    gdf["area_km2"] = gdf.geometry.area * _KM2_PER_M2
    gdf["npts"] = gdf.geometry.apply(
        lambda g: len(g.exterior.coords) if g.geom_type == "Polygon" else 0
    )
    filtered = gdf[(gdf["area_km2"] >= min_area_km2) & (gdf["npts"] >= min_points)].copy()
    # Simplify polygons that exceed max_points to avoid huge SVG files.
    if max_points > 0:
        oversized = filtered["npts"] > max_points
        if oversized.any():
            filtered.loc[oversized, "geometry"] = filtered.loc[oversized, "geometry"].apply(
                lambda g: _simplify_to(g, max_points)
            )
            filtered["npts"] = filtered.geometry.apply(
                lambda g: len(g.exterior.coords) if g.geom_type == "Polygon" else 0
            )
    return filtered


def _simplify_to(geometry: object, max_points: int) -> object:
    """Simplify a polygon to approximately ``max_points`` exterior coords.

    Uses a heuristic tolerance (1% of the polygon's diameter) rather than a
    binary search, so it runs in O(n) time instead of O(n log n).
    """
    import math

    g = geometry
    npts = len(g.exterior.coords)  # type: ignore[union-attr]
    if npts <= max_points:
        return g
    # Estimate a tolerance proportional to polygon size.
    # Scale up until we're under the cap (at most a few iterations).
    tolerance = math.sqrt(g.area) / 100  # type: ignore[union-attr]
    for _ in range(20):
        simplified = g.simplify(tolerance, preserve_topology=True)  # type: ignore[union-attr]
        if len(simplified.exterior.coords) <= max_points:
            return simplified
        tolerance *= 2.0
    return simplified


def _load_ne_countries(source: Path) -> GeoDataFrame:
    """Load Natural Earth countries reprojected to equal-area."""
    import geopandas as gpd

    ne = gpd.read_file(source, encoding=_NE_ENCODING).to_crs(_EQUAL_AREA_CRS)
    return ne[["ADMIN", "BRK_NAME", "ISO_A3", "geometry"]].copy()


def _assign_names(frame: GeoDataFrame, ne: GeoDataFrame) -> GeoDataFrame:
    """Spatial join OSM polygons with NE countries; fall back to nearest country."""
    import geopandas as gpd
    from pyproj import Transformer

    centroids = frame.copy()
    centroids["geometry"] = frame.geometry.centroid

    # First pass: exact within-country match
    within = gpd.sjoin(centroids, ne[["ADMIN", "BRK_NAME", "ISO_A3", "geometry"]],
                       how="left", predicate="within")
    within["geometry"] = frame.geometry.values

    # Second pass: nearest-country for unmatched (ocean islands, etc.)
    unmatched_mask = within["ADMIN"].isna()
    if unmatched_mask.any():
        unmatched_centroids = centroids[unmatched_mask].copy()
        nearest = gpd.sjoin_nearest(
            unmatched_centroids,
            ne[["ADMIN", "BRK_NAME", "ISO_A3", "geometry"]],
            how="left",
        ).drop_duplicates(subset=unmatched_centroids.index.name or None, keep="first")
        # Align index before filling
        nearest = nearest.loc[~nearest.index.duplicated(keep="first")]
        nearest = nearest.reindex(unmatched_centroids.index)
        nearest["geometry"] = frame.geometry[unmatched_mask].values
        # Fill in the missing names
        for col in ("ADMIN", "BRK_NAME", "ISO_A3"):
            within.loc[unmatched_mask, col] = nearest[col].values

    within["name"] = within.apply(_best_name, axis=1)

    # Add centroid lon/lat for use in filenames.
    t = Transformer.from_crs(_EQUAL_AREA_CRS, "EPSG:4326", always_xy=True)
    cx = frame.geometry.centroid.x
    cy = frame.geometry.centroid.y
    lons, lats = t.transform(cx.values, cy.values)
    within["lon"] = lons
    within["lat"] = lats

    return within[["geometry", "area_km2", "npts", "name", "lon", "lat"]].copy()


def _best_name(row: object) -> str:
    """Pick the best ASCII-safe name for a row, falling back to 'Island'."""
    import re

    for field in ("ADMIN", "BRK_NAME", "ISO_A3"):
        value = getattr(row, field, None)
        if not isinstance(value, str) or not value:
            continue
        if value in ("-99", "nan", "-"):
            continue
        if "�" in value or any(ord(c) > 127 for c in value):
            continue
        sanitised = re.sub(r"[^\w\-]", "_", value).strip("_")
        if sanitised and sanitised != "-":
            return sanitised
    return "Island"


def _write_candidate(
    out_dir: Path, name: str, index: int, lon: float, lat: float, geometry: object
) -> None:
    """Write one ``<polygon>`` SVG for the exterior ring with viewBox for direct viewing.

    Filename format: ``<Country>__<lon><EW>_<lat><NS>__<index>.svg``
    e.g. ``Indonesia__116.87E_8.50S__23070.svg``
    """
    coords = list(getattr(getattr(geometry, "exterior", None), "coords", []))
    if len(coords) < 3:
        return
    xs = [float(x) for x, y in coords]
    ys = [float(y) for x, y in coords]

    # Reproject to lon/lat degrees (EPSG:4326) so shapes look correct visually
    # (matching what you see on Google Maps) and open properly in vector editors.
    # The shape matcher normalises scale/rotation, so lon/lat is fine for matching.
    from pyproj import Transformer

    t = Transformer.from_crs(_EQUAL_AREA_CRS, "EPSG:4326", always_xy=True)
    lons, lats = t.transform(xs, ys)

    minx, maxx = min(lons), max(lons)
    miny, maxy = min(lats), max(lats)
    pad = max(maxx - minx, maxy - miny) * 0.05 or 0.001
    vb = f"{minx - pad} {miny - pad} {maxx - minx + 2 * pad} {maxy - miny + 2 * pad}"
    pts_geo = " ".join(f"{lons[i]},{lats[i]}" for i in range(len(lons)))
    lon_str = f"{abs(lon):.2f}{'E' if lon >= 0 else 'W'}"
    lat_str = f"{abs(lat):.2f}{'N' if lat >= 0 else 'S'}"
    path = out_dir / f"{name}__{lon_str}_{lat_str}__{index:05d}.svg"
    sw = (maxx - minx) * 0.002
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="{vb}">'
        f'<polygon points="{pts_geo}" fill="#2d6a4f" stroke="#1b4332" stroke-width="{sw}"/>'
        f"</svg>"
    )
    path.write_text(svg, encoding="utf-8")


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="prep_candidates_osm",
        description="Convert OSM land polygons to high-resolution candidate SVG files.",
    )
    p.add_argument("osm_source", help="OSM land_polygons.shp file")
    p.add_argument("ne_source", help="Natural Earth ne_10m_admin_0_countries.shp for naming")
    p.add_argument("out_dir", help="directory to write candidate SVG files into")
    p.add_argument("--min-area-km2", type=float, default=1.0,
                   help="drop polygons smaller than this in km² (default: 1)")
    p.add_argument("--min-points", type=int, default=50,
                   help="drop polygons with fewer exterior ring points (default: 50)")
    p.add_argument("--max-points", type=int, default=4000,
                   help="simplify polygons with more points than this (default: 4000, 0=unlimited)")
    p.add_argument("--max-candidates", type=int, default=5000,
                   help="cap total output (largest first, 0=unlimited, default: 5000)")
    return p


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
