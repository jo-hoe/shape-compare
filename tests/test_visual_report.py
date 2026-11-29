"""Tests for scripts/visual_report.py."""

from __future__ import annotations

import base64
import io
import json
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))

from conftest import circle, triangle, write_svg  # noqa: E402
from shapematch.config import CANVAS_SIZE  # noqa: E402
from shapematch.geometry import polygon_to_mask  # noqa: E402
from visual_report import (  # noqa: E402
    _RESAMPLE_N,
    _best_rotation_mask,
    _count_svg_points,
    _fix_orientation,
    _iou,
    _load_contour,
    _load_display_mask,
    _load_results,
    _overlap_png_b64,
    _resolve_candidate,
    _rotate_contour,
    main,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _write_results(path: Path, entries: list[dict]) -> Path:  # type: ignore[type-arg]
    path.write_text(json.dumps(entries), encoding="utf-8")
    return path


def _make_query(tmp_path: Path) -> tuple[Path, Path, Path]:
    """Write target SVG, one candidate SVG, and a results JSON."""
    target = write_svg(tmp_path / "target.svg", triangle())
    cand = write_svg(tmp_path / "cand.svg", circle())
    results = _write_results(
        tmp_path / "results.json",
        [{"candidate": "cand.svg", "score": 0.95, "efd_dist": 0.1, "hu_dist": 1.0,
          "sc_dist": None, "mirrored": False, "best_aspect": 1.0}],
    )
    return target, cand, results


# ---------------------------------------------------------------------------
# _load_results
# ---------------------------------------------------------------------------


def test_load_results_parses_json(tmp_path: Path) -> None:
    p = _write_results(tmp_path / "r.json", [{"candidate": "a.svg", "score": 0.9}])
    result = _load_results(p)
    assert result == [{"candidate": "a.svg", "score": 0.9}]


def test_load_results_empty_list(tmp_path: Path) -> None:
    p = tmp_path / "empty.json"
    p.write_text("[]", encoding="utf-8")
    assert _load_results(p) == []


# ---------------------------------------------------------------------------
# _resolve_candidate
# ---------------------------------------------------------------------------


def test_resolve_candidate_relative(tmp_path: Path) -> None:
    f = write_svg(tmp_path / "shape.svg", triangle())
    resolved = _resolve_candidate("shape.svg", tmp_path)
    assert resolved == f


def test_resolve_candidate_absolute(tmp_path: Path) -> None:
    f = write_svg(tmp_path / "shape.svg", triangle())
    resolved = _resolve_candidate(str(f), tmp_path)
    assert resolved == f


def test_resolve_candidate_missing_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="candidate not found"):
        _resolve_candidate("nope.svg", tmp_path)


# ---------------------------------------------------------------------------
# _load_contour
# ---------------------------------------------------------------------------


def test_load_contour_returns_resampled_contour(tmp_path: Path) -> None:
    p = write_svg(tmp_path / "t.svg", triangle())
    contour = _load_contour(p, samples=100)
    assert contour.ndim == 2
    assert contour.shape[1] == 2
    assert len(contour) == _RESAMPLE_N


def test_load_display_mask_returns_canvas_sized_mask(tmp_path: Path) -> None:
    p = write_svg(tmp_path / "t.svg", triangle())
    mask = _load_display_mask(p, samples=100)
    assert mask.shape == (CANVAS_SIZE, CANVAS_SIZE)


# ---------------------------------------------------------------------------
# _count_svg_points
# ---------------------------------------------------------------------------


def test_count_svg_points_triangle(tmp_path: Path) -> None:
    p = write_svg(tmp_path / "t.svg", triangle())
    # triangle() produces 3 points; write_svg wraps them in a <polygon points="...">
    assert _count_svg_points(p) == len(triangle())


def test_count_svg_points_no_polygon(tmp_path: Path) -> None:
    p = tmp_path / "empty.svg"
    p.write_text('<svg xmlns="http://www.w3.org/2000/svg"/>', encoding="utf-8")
    assert _count_svg_points(p) == 0


# ---------------------------------------------------------------------------
# _rotate_contour
# ---------------------------------------------------------------------------


def test_rotate_contour_180_degrees() -> None:
    pts = np.array([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]], dtype=np.float32)
    rotated = _rotate_contour(pts, np.pi)
    assert np.allclose(rotated, -pts, atol=1e-5)


def test_rotate_contour_zero_is_identity() -> None:
    pts = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
    assert np.allclose(_rotate_contour(pts, 0.0), pts, atol=1e-5)


# ---------------------------------------------------------------------------
# _fix_orientation
# ---------------------------------------------------------------------------


def test_fix_orientation_flips_positive_skew() -> None:
    """A contour with positive y-skewness should be flipped 180 degrees."""
    # Triangle with heavy top (positive skewness in y: outlier at positive y)
    pts = np.array([[0.0, 2.0], [-1.0, -0.5], [1.0, -0.5]], dtype=np.float32)
    skew_before = float(np.mean(pts[:, 1] ** 3))
    assert skew_before > 0
    fixed = _fix_orientation(pts)
    assert np.allclose(fixed, -pts, atol=1e-6)


def test_fix_orientation_keeps_negative_skew() -> None:
    """A contour with negative y-skewness should be left unchanged."""
    pts = np.array([[0.0, -2.0], [-1.0, 0.5], [1.0, 0.5]], dtype=np.float32)
    skew_before = float(np.mean(pts[:, 1] ** 3))
    assert skew_before < 0
    fixed = _fix_orientation(pts)
    assert np.allclose(fixed, pts, atol=1e-6)


# ---------------------------------------------------------------------------
# _iou
# ---------------------------------------------------------------------------


def test_iou_identical_masks_is_one() -> None:
    mask = np.zeros((CANVAS_SIZE, CANVAS_SIZE), dtype=np.uint8)
    mask[100:200, 100:200] = 255
    assert abs(_iou(mask, mask) - 1.0) < 1e-6


def test_iou_disjoint_masks_is_zero() -> None:
    a = np.zeros((CANVAS_SIZE, CANVAS_SIZE), dtype=np.uint8)
    a[:10, :10] = 255
    b = np.zeros((CANVAS_SIZE, CANVAS_SIZE), dtype=np.uint8)
    b[400:410, 400:410] = 255
    assert _iou(a, b) == 0.0


def test_iou_half_overlap() -> None:
    a = np.zeros((CANVAS_SIZE, CANVAS_SIZE), dtype=np.uint8)
    a[100:200, 100:200] = 255  # 100x100 = 10000 px
    b = np.zeros((CANVAS_SIZE, CANVAS_SIZE), dtype=np.uint8)
    b[100:200, 150:250] = 255  # overlaps 50 columns → inter=5000, union=15000
    iou = _iou(a, b)
    assert abs(iou - 5000 / 15000) < 1e-4


def test_iou_empty_masks_is_zero() -> None:
    empty = np.zeros((CANVAS_SIZE, CANVAS_SIZE), dtype=np.uint8)
    assert _iou(empty, empty) == 0.0


# ---------------------------------------------------------------------------
# _best_rotation_mask
# ---------------------------------------------------------------------------


def test_best_rotation_mask_identity_maximises_overlap(tmp_path: Path) -> None:
    """Rotating a shape to match itself should produce maximal overlap."""
    p = write_svg(tmp_path / "t.svg", triangle())
    contour = _load_contour(p, samples=100)
    target_mask = polygon_to_mask(contour)
    best_mask = _best_rotation_mask(target_mask, contour)
    # At least some overlap
    overlap = int(np.count_nonzero((target_mask > 0) & (best_mask > 0)))
    assert overlap > 0


# ---------------------------------------------------------------------------
# _overlap_png_b64
# ---------------------------------------------------------------------------


def test_overlap_identical_masks_all_green(tmp_path: Path) -> None:
    """Two identical masks → every foreground pixel is in the overlap (green)."""
    p = write_svg(tmp_path / "t.svg", triangle())
    contour = _load_contour(p, samples=100)
    mask = polygon_to_mask(contour)
    b64 = _overlap_png_b64(mask, mask)
    img = np.array(Image.open(io.BytesIO(base64.b64decode(b64))))
    green_pixels = np.all(img == [78, 204, 163], axis=-1).sum()
    amber_pixels = np.all(img == [245, 166, 35], axis=-1).sum()
    blue_pixels  = np.all(img == [74, 144, 217], axis=-1).sum()
    assert green_pixels > 0
    assert amber_pixels == 0
    assert blue_pixels == 0


def test_overlap_disjoint_masks_no_green() -> None:
    """Fully disjoint masks → no overlap pixels at all."""
    top_left = np.zeros((CANVAS_SIZE, CANVAS_SIZE), dtype=np.uint8)
    top_left[:CANVAS_SIZE // 4, :CANVAS_SIZE // 4] = 255
    bot_right = np.zeros((CANVAS_SIZE, CANVAS_SIZE), dtype=np.uint8)
    bot_right[3 * CANVAS_SIZE // 4:, 3 * CANVAS_SIZE // 4:] = 255
    b64 = _overlap_png_b64(top_left, bot_right)
    img = np.array(Image.open(io.BytesIO(base64.b64decode(b64))))
    green_pixels = np.all(img == [78, 204, 163], axis=-1).sum()
    assert green_pixels == 0


# ---------------------------------------------------------------------------
# main() / run()
# ---------------------------------------------------------------------------


def test_main_missing_target_exits_2(tmp_path: Path) -> None:
    results = _write_results(tmp_path / "r.json", [])
    code = main([
        str(tmp_path / "nope.svg"), "--json", str(results),
        "--candidates-dir", str(tmp_path), "--no-open",
    ])
    assert code == 2


def test_main_missing_json_exits_2(tmp_path: Path) -> None:
    target = write_svg(tmp_path / "t.svg", triangle())
    code = main([
        str(target), "--json", str(tmp_path / "nope.json"),
        "--candidates-dir", str(tmp_path), "--no-open",
    ])
    assert code == 2


def test_main_empty_json_exits_2(tmp_path: Path) -> None:
    target = write_svg(tmp_path / "t.svg", triangle())
    empty = tmp_path / "empty.json"
    empty.write_text("[]", encoding="utf-8")
    code = main([
        str(target), "--json", str(empty),
        "--candidates-dir", str(tmp_path), "--no-open",
    ])
    assert code == 2


def test_main_all_candidates_missing_exits_2(tmp_path: Path) -> None:
    target, _cand, results = _make_query(tmp_path)
    _cand.unlink()
    code = main([
        str(target), "--json", str(results),
        "--candidates-dir", str(tmp_path), "--no-open",
    ])
    assert code == 2


def test_main_writes_html(tmp_path: Path) -> None:
    target, _cand, results = _make_query(tmp_path)
    out = tmp_path / "report.html"
    code = main([
        str(target), "--json", str(results),
        "--candidates-dir", str(tmp_path),
        "--out", str(out), "--no-open",
    ])
    assert code == 0
    assert out.exists()
    content = out.read_text(encoding="utf-8")
    assert "data:image/png;base64," in content
    assert "cand.svg" in content
    assert "IoU" in content


def test_main_respects_out_path(tmp_path: Path) -> None:
    target, _cand, results = _make_query(tmp_path)
    out = tmp_path / "custom_name.html"
    code = main([
        str(target), "--json", str(results),
        "--candidates-dir", str(tmp_path),
        "--out", str(out), "--no-open",
    ])
    assert code == 0
    assert out.exists()


def test_main_no_open_suppresses_browser(tmp_path: Path) -> None:
    target, _cand, results = _make_query(tmp_path)
    out = tmp_path / "report.html"
    with patch("visual_report.webbrowser.open") as mock_open:
        main([
            str(target), "--json", str(results),
            "--candidates-dir", str(tmp_path),
            "--out", str(out), "--no-open",
        ])
        mock_open.assert_not_called()


def test_main_opens_browser_by_default(tmp_path: Path) -> None:
    target, _cand, results = _make_query(tmp_path)
    out = tmp_path / "report.html"
    with patch("visual_report.webbrowser.open") as mock_open:
        main([
            str(target), "--json", str(results),
            "--candidates-dir", str(tmp_path),
            "--out", str(out),
        ])
        mock_open.assert_called_once()
