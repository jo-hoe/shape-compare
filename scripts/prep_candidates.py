"""Prepare Natural Earth landmasses as one-polygon candidate SVG files.

A standalone conversion script that turns public-domain Natural Earth vector
data into the tool's native SVG format (a ``<polygon>`` per file) -- one file
per country/island -- which ``shape-compare`` then consumes from a directory.

This script is **not** part of the core ``shapematch`` package and has no
dependency on it. It requires the ``[prep]`` extras::

    pip install -e .[prep]

Usage::

    python scripts/prep_candidates.py NATURAL_EARTH.shp data/candidates \\
        --min-area-km2 500

Each exploded polygon's exterior ring is written verbatim in an equal-area
projection -- no rasterisation, so no re-tracing loss. Files are named
``<ISO_A3>__<index>.svg`` (falling back to ``XXX`` when no ISO code is found),
so a country split into islands yields one candidate file per landmass.

Supported input formats: anything GDAL/OGR can read -- ``.shp``, ``.gpkg``,
``.geojson``, etc.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from geopandas import GeoDataFrame
    from shapely.geometry.base import BaseGeometry

# World Equal Area (Mollweide); metres, so areas are comparable across latitudes.
_EQUAL_AREA_CRS = "ESRI:54009"
_KM2_PER_M2 = 1e-6
_MIN_RING_POINTS = 3


@dataclass(frozen=True)
class PrepConfig:
    """Resolved inputs for a single preparation run."""

    source: Path
    out_dir: Path
    min_area_km2: float
    min_points: int


def main(argv: list[str] | None = None) -> int:
    """Parse arguments and write candidate SVG files. Returns an exit code."""
    args = _build_parser().parse_args(argv)
    config = PrepConfig(
        source=Path(args.source),
        out_dir=Path(args.out_dir),
        min_area_km2=args.min_area_km2,
        min_points=args.min_points,
    )
    if not config.source.is_file():
        print(f"error: source not found: {config.source}", file=sys.stderr)
        return 2
    written = prepare(config)
    print(f"wrote {written} candidate polygons to {config.out_dir}")
    return 0 if written else 1


def prepare(config: PrepConfig) -> int:
    """Read, reproject, explode, filter, and write candidates. Returns the count."""
    frame = _load_equal_area(config.source)
    config.out_dir.mkdir(parents=True, exist_ok=True)
    written = 0
    for index, row in enumerate(_iter_landmasses(frame, config.min_area_km2, config.min_points)):
        _write_candidate(config.out_dir, row.name, index, row.ring)
        written += 1
    return written


@dataclass(frozen=True)
class _Landmass:
    """One exploded polygon ready to serialise."""

    name: str  # sanitised country name used in the filename
    ring: list[list[float]]


def _load_equal_area(source: Path) -> GeoDataFrame:  # pragma: no cover
    """Load the source vector file reprojected to an equal-area CRS.

    Natural Earth shapefiles ship with a ``.cpg`` that claims UTF-8 but the
    data is Windows-1252 encoded. Passing ``encoding="cp1252"`` ensures that
    accented characters (e.g. ``Å`` in Åland) are decoded correctly.
    """
    import geopandas as gpd

    frame = gpd.read_file(source, encoding="cp1252")
    return frame.to_crs(_EQUAL_AREA_CRS)


def _iter_landmasses(
    frame: GeoDataFrame, min_area_km2: float, min_points: int
) -> list[_Landmass]:
    """Explode multipart geometries and keep rings above the area and point floors."""
    exploded = frame.explode(index_parts=False, ignore_index=True)
    landmasses: list[_Landmass] = []
    for _, row in exploded.iterrows():
        ring = _exterior_ring(row.geometry)
        if ring is None:
            continue
        if _area_km2(row.geometry) < min_area_km2:
            continue
        if len(ring) < min_points:
            continue
        landmasses.append(_Landmass(name=_country_name(row), ring=ring))
    return landmasses
    return landmasses


def _exterior_ring(geometry: BaseGeometry | None) -> list[list[float]] | None:
    """Return a polygon's exterior ring as ``[[x, y], ...]``, or ``None``."""
    if geometry is None or geometry.geom_type != "Polygon":
        return None
    coords = [[float(x), float(y)] for x, y in geometry.exterior.coords]
    return coords if len(coords) >= _MIN_RING_POINTS else None


def _area_km2(geometry: BaseGeometry) -> float:
    """Area of an equal-area geometry in square kilometres."""
    return float(geometry.area) * _KM2_PER_M2


def _country_name(row: object) -> str:
    """Best-effort ASCII-safe country name for the filename.

    Tries name fields in preference order, skipping any that contain
    non-ASCII characters (which can be mojibake from mis-detected encoding)
    or the Unicode replacement character.  Falls back to the ISO A3 code.
    """
    for field in ("ADMIN", "BRK_NAME", "NAME_SORT", "NAME", "NAME_LONG"):
        value = getattr(row, field, None)
        if not isinstance(value, str) or not value or value in ("-99", "nan"):
            continue
        if "�" in value:
            continue
        if any(ord(c) > 127 for c in value):
            continue
        return _sanitise_name(value)
    # Fall back to ISO code
    for field in ("ISO_A3", "ADM0_A3", "SOV_A3"):
        value = getattr(row, field, None)
        if isinstance(value, str) and value and value != "-99":
            return value
    return "Unknown"


def _sanitise_name(name: str) -> str:
    """Replace characters unsafe in filenames with underscores."""
    import re

    # Also replace the Unicode replacement character (U+FFFD) which indicates
    # mojibake from a mis-detected source encoding.
    cleaned = name.replace("�", "_")
    return re.sub(r"[^\w\-]", "_", cleaned).strip("_") or "Unknown"


def _write_candidate(out_dir: Path, name: str, index: int, ring: list[list[float]]) -> None:
    """Write one ``<polygon>`` SVG file for the ring with viewBox for direct viewing."""
    path = out_dir / f"{name}__{index:04d}.svg"
    xs = [float(x) for x, y in ring]
    ys = [float(y) for x, y in ring]
    minx, maxx = min(xs), max(xs)
    miny, maxy = min(ys), max(ys)
    pad = max(maxx - minx, maxy - miny) * 0.05 or 1.0
    vb = f"{minx - pad} {miny - pad} {maxx - minx + 2 * pad} {maxy - miny + 2 * pad}"
    pts = " ".join(f"{float(x)},{float(y)}" for x, y in ring)
    sw = (maxx - minx) * 0.002
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="{vb}">'
        f'<polygon points="{pts}" fill="#2d6a4f" stroke="#1b4332" stroke-width="{sw}"/>'
        f"</svg>"
    )
    path.write_text(svg, encoding="utf-8")


def _build_parser() -> argparse.ArgumentParser:
    """Construct the argument parser."""
    p = argparse.ArgumentParser(
        prog="prep_candidates",
        description="Convert a Natural Earth vector file to candidate SVG files.",
    )
    p.add_argument("source", help="Natural Earth vector file (.shp/.gpkg/.geojson)")
    p.add_argument("out_dir", help="directory to write candidate SVG files into")
    p.add_argument(
        "--min-area-km2",
        type=float,
        default=500.0,
        help="drop landmasses smaller than this in km² (default: 500)",
    )
    p.add_argument(
        "--min-points",
        type=int,
        default=10,
        help="drop polygons with fewer exterior ring points than this (default: 10)",
    )
    return p


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
