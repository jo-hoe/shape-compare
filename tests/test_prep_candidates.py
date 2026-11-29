"""Tests for scripts/prep_candidates.py.

All fixtures are synthetic -- no real shapefiles required. We mock
``_load_equal_area`` so the test suite never needs geopandas installed
in the CI environment (geopandas is a [prep] extra, not a dev dep).
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from xml.etree import ElementTree

import pytest

# ``scripts/`` is not a package, so add it to sys.path for the import.
sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))

from prep_candidates import (  # noqa: E402
    PrepConfig,
    _area_km2,
    _country_name,
    _exterior_ring,
    _iter_landmasses,
    _sanitise_name,
    _write_candidate,
    main,
    prepare,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_polygon(coords: list[tuple[float, float]]) -> object:
    """Return a minimal Shapely-like Polygon stub."""
    from shapely.geometry import Polygon

    return Polygon(coords)


def _make_frame(rows: list[dict]) -> object:  # type: ignore[return]
    """Build a minimal GeoDataFrame stub from a list of row dicts."""
    try:
        import geopandas as gpd
        import pandas as pd
    except ImportError:
        pytest.skip("geopandas not installed")

    geoms = []
    records = []
    for row in rows:
        geoms.append(row["geometry"])
        records.append({k: v for k, v in row.items() if k != "geometry"})
    df = pd.DataFrame(records)
    return gpd.GeoDataFrame(df, geometry=geoms, crs="ESRI:54009")


# ---------------------------------------------------------------------------
# _exterior_ring
# ---------------------------------------------------------------------------


def test_exterior_ring_returns_coords() -> None:
    poly = _make_polygon([(0, 0), (1, 0), (1, 1), (0, 1), (0, 0)])
    ring = _exterior_ring(poly)
    assert ring is not None
    assert len(ring) >= 3
    assert all(len(pt) == 2 for pt in ring)


def test_exterior_ring_none_for_none() -> None:
    assert _exterior_ring(None) is None


def test_exterior_ring_none_for_non_polygon() -> None:
    from shapely.geometry import LineString

    assert _exterior_ring(LineString([(0, 0), (1, 1)])) is None


def test_exterior_ring_none_for_degenerate() -> None:
    # A polygon with fewer than _MIN_RING_POINTS exterior coords after float conversion.
    # Shapely won't build a 1-point polygon, so we fake the geometry object.
    stub = SimpleNamespace(geom_type="Polygon", exterior=SimpleNamespace(coords=[(0.0, 0.0)]))
    assert _exterior_ring(stub) is None  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# _area_km2
# ---------------------------------------------------------------------------


def test_area_km2_square_metre() -> None:
    # 1000 m × 1000 m square = 1 km²
    poly = _make_polygon([(0, 0), (1000, 0), (1000, 1000), (0, 1000), (0, 0)])
    assert abs(_area_km2(poly) - 1.0) < 1e-6


# ---------------------------------------------------------------------------
# _sanitise_name
# ---------------------------------------------------------------------------


def test_sanitise_name_replaces_spaces() -> None:
    assert _sanitise_name("United States") == "United_States"


def test_sanitise_name_replaces_special_chars() -> None:
    # Accented letters are kept (\w matches unicode); apostrophe and space are replaced
    assert _sanitise_name("Côte d'Ivoire") == "Côte_d_Ivoire"


def test_sanitise_name_keeps_hyphens() -> None:
    assert _sanitise_name("Guinea-Bissau") == "Guinea-Bissau"


def test_sanitise_name_empty_fallback() -> None:
    assert _sanitise_name("") == "Unknown"


# ---------------------------------------------------------------------------
# _country_name
# ---------------------------------------------------------------------------


def test_country_name_prefers_admin_field() -> None:
    row = SimpleNamespace(
        ADMIN="Germany", BRK_NAME="Germany", NAME_SORT="Germany",
        NAME="Germany", NAME_LONG="Germany", ISO_A3="DEU", ADM0_A3="DEU", SOV_A3="DEU"
    )
    assert _country_name(row) == "Germany"


def test_country_name_falls_back_to_name() -> None:
    row = SimpleNamespace(ADMIN="-99", BRK_NAME="-99", NAME_SORT="-99",
                          NAME="Germany", NAME_LONG="-99",
                          ISO_A3="DEU", ADM0_A3="DEU", SOV_A3="DEU")
    assert _country_name(row) == "Germany"


def test_country_name_skips_mojibake() -> None:
    # ADMIN has mojibake; BRK_NAME is clean ASCII
    row = SimpleNamespace(ADMIN="S\xc3o Tom\xe9", BRK_NAME="Sao Tome", NAME_SORT="Sao Tome",
                          NAME="S\xc3o Tom\xe9", NAME_LONG="S\xc3o Tom\xe9",
                          ISO_A3="STP", ADM0_A3="-99", SOV_A3="-99")
    assert _country_name(row) == "Sao_Tome"


def test_country_name_falls_back_to_iso() -> None:
    row = SimpleNamespace(ADMIN="-99", BRK_NAME="-99", NAME_SORT="-99",
                          NAME="-99", NAME_LONG="-99",
                          ISO_A3="DEU", ADM0_A3="-99", SOV_A3="-99")
    assert _country_name(row) == "DEU"


def test_country_name_defaults_to_unknown() -> None:
    assert _country_name(SimpleNamespace()) == "Unknown"


# ---------------------------------------------------------------------------
# _write_candidate
# ---------------------------------------------------------------------------


def test_write_candidate_creates_valid_svg(tmp_path: Path) -> None:
    ring = [[0.0, 0.0], [100.0, 0.0], [100.0, 100.0], [0.0, 0.0]]
    _write_candidate(tmp_path, "Germany", 7, ring)
    out = tmp_path / "Germany__0007.svg"
    assert out.exists()
    # Must be valid XML with a <polygon> element.
    root = ElementTree.fromstring(out.read_text(encoding="utf-8"))
    polys = root.findall(".//{http://www.w3.org/2000/svg}polygon") or root.findall(".//polygon")
    assert polys, "no <polygon> element in output SVG"
    pts = polys[0].get("points", "")
    assert "0.0,0.0" in pts


def test_write_candidate_filename_format(tmp_path: Path) -> None:
    _write_candidate(tmp_path, "Norway", 42, [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    assert (tmp_path / "Norway__0042.svg").exists()


# ---------------------------------------------------------------------------
# _iter_landmasses  (needs geopandas)
# ---------------------------------------------------------------------------


def test_iter_landmasses_filters_by_area() -> None:
    pytest.importorskip("geopandas")
    # small: ~0.0001 km², large: ~100 km²
    small = _make_polygon([(0, 0), (10, 0), (10, 10), (0, 0)])
    large = _make_polygon([(0, 0), (10000, 0), (10000, 10000), (0, 0)])
    frame = _make_frame([
        {"geometry": small, "NAME": "Small", "ADMIN": "-99", "NAME_LONG": "-99",
         "BRK_NAME": "-99", "ISO_A3": "SML", "ADM0_A3": "-99", "SOV_A3": "-99"},
        {"geometry": large, "NAME": "Large", "ADMIN": "-99", "NAME_LONG": "-99",
         "BRK_NAME": "-99", "ISO_A3": "LRG", "ADM0_A3": "-99", "SOV_A3": "-99"},
    ])
    result = _iter_landmasses(frame, min_area_km2=1.0, min_points=3)
    names = [lm.name for lm in result]
    assert "Large" in names
    assert "Small" not in names


def test_iter_landmasses_name_assigned() -> None:
    pytest.importorskip("geopandas")
    poly = _make_polygon([(0, 0), (10000, 0), (10000, 10000), (0, 0)])
    frame = _make_frame([
        {"geometry": poly, "NAME": "Norway", "ADMIN": "-99", "NAME_LONG": "-99",
         "BRK_NAME": "-99", "ISO_A3": "NOR", "ADM0_A3": "-99", "SOV_A3": "-99"},
    ])
    result = _iter_landmasses(frame, min_area_km2=0.0, min_points=3)
    assert result[0].name == "Norway"


def test_iter_landmasses_filters_by_min_points() -> None:
    pytest.importorskip("geopandas")
    # Triangle = 4 coords (3 unique + closing), pentagon = 6 coords
    triangle = _make_polygon([(0, 0), (10000, 0), (5000, 10000), (0, 0)])
    pentagon = _make_polygon([
        (0, 0), (10000, 0), (12000, 8000), (5000, 14000), (-2000, 8000), (0, 0)
    ])
    frame = _make_frame([
        {"geometry": triangle, "NAME": "Tri", "ADMIN": "-99", "NAME_LONG": "-99",
         "BRK_NAME": "-99", "ISO_A3": "TRI", "ADM0_A3": "-99", "SOV_A3": "-99"},
        {"geometry": pentagon, "NAME": "Pent", "ADMIN": "-99", "NAME_LONG": "-99",
         "BRK_NAME": "-99", "ISO_A3": "PNT", "ADM0_A3": "-99", "SOV_A3": "-99"},
    ])
    # min_points=5 should drop triangle (4 coords) but keep pentagon (6 coords)
    result = _iter_landmasses(frame, min_area_km2=0.0, min_points=5)
    names = [lm.name for lm in result]
    assert "Pent" in names
    assert "Tri" not in names


# ---------------------------------------------------------------------------
# prepare  (mocked _load_equal_area)
# ---------------------------------------------------------------------------


def _patched_prepare(tmp_path: Path, min_area_km2: float = 0.0) -> int:
    """Run prepare() with _load_equal_area mocked to return a synthetic frame."""
    pytest.importorskip("geopandas")
    poly = _make_polygon([(0, 0), (10000, 0), (10000, 10000), (0, 0)])
    frame = _make_frame([
        {"geometry": poly, "NAME": "Test", "ADMIN": "-99", "NAME_LONG": "-99",
         "BRK_NAME": "-99", "ISO_A3": "TST", "ADM0_A3": "-99", "SOV_A3": "-99"},
    ])
    config = PrepConfig(
        source=Path("fake.shp"), out_dir=tmp_path,
        min_area_km2=min_area_km2, min_points=3,
    )
    with patch("prep_candidates._load_equal_area", return_value=frame):
        return prepare(config)


def test_prepare_writes_svg_files(tmp_path: Path) -> None:
    written = _patched_prepare(tmp_path)
    assert written == 1
    svgs = list(tmp_path.glob("*.svg"))
    assert len(svgs) == 1
    assert svgs[0].suffix == ".svg"


def test_prepare_returns_zero_when_all_filtered(tmp_path: Path) -> None:
    # min_area huge enough to drop everything
    written = _patched_prepare(tmp_path, min_area_km2=1e12)
    assert written == 0


def test_prepare_creates_out_dir(tmp_path: Path) -> None:
    pytest.importorskip("geopandas")
    poly = _make_polygon([(0, 0), (10000, 0), (10000, 10000), (0, 0)])
    frame = _make_frame([
        {"geometry": poly, "NAME": "Test", "ADMIN": "-99", "NAME_LONG": "-99",
         "BRK_NAME": "-99", "ISO_A3": "TST", "ADM0_A3": "-99", "SOV_A3": "-99"},
    ])
    new_dir = tmp_path / "new" / "nested"
    config = PrepConfig(source=Path("fake.shp"), out_dir=new_dir, min_area_km2=0.0, min_points=3)
    with patch("prep_candidates._load_equal_area", return_value=frame):
        prepare(config)
    assert new_dir.is_dir()


# ---------------------------------------------------------------------------
# main() CLI
# ---------------------------------------------------------------------------


def test_main_missing_source_exits_2(tmp_path: Path) -> None:
    code = main([str(tmp_path / "nope.shp"), str(tmp_path / "out")])
    assert code == 2


def test_main_success(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    pytest.importorskip("geopandas")
    source = tmp_path / "fake.shp"
    source.touch()
    out = tmp_path / "out"
    poly = _make_polygon([(0, 0), (10000, 0), (10000, 10000), (0, 0)])
    frame = _make_frame([
        {"geometry": poly, "NAME": "Test", "ADMIN": "-99", "NAME_LONG": "-99",
         "BRK_NAME": "-99", "ISO_A3": "TST", "ADM0_A3": "-99", "SOV_A3": "-99"},
    ])
    with patch("prep_candidates._load_equal_area", return_value=frame):
        code = main([str(source), str(out), "--min-area-km2", "0", "--min-points", "3"])
    assert code == 0
    captured = capsys.readouterr()
    assert "wrote 1" in captured.out


def test_main_no_output_exits_1(tmp_path: Path) -> None:
    pytest.importorskip("geopandas")
    source = tmp_path / "fake.shp"
    source.touch()
    out = tmp_path / "out"
    poly = _make_polygon([(0, 0), (10000, 0), (10000, 10000), (0, 0)])
    frame = _make_frame([
        {"geometry": poly, "NAME": "Test", "ADMIN": "-99", "NAME_LONG": "-99",
         "BRK_NAME": "-99", "ISO_A3": "TST", "ADM0_A3": "-99", "SOV_A3": "-99"},
    ])
    with patch("prep_candidates._load_equal_area", return_value=frame):
        code = main([str(source), str(out), "--min-area-km2", "1e18"])
    assert code == 1
