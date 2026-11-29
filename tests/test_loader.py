"""Loader tests: SVG parsing, safety rejection, and round-trip fidelity."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from conftest import circle, write_svg, write_svg_multi
from shapematch.config import MAX_SVG_BYTES
from shapematch.loader import load_polygon


def test_loads_valid_svg(tmp_path: Path) -> None:
    path = write_svg(tmp_path / "c.svg", circle())
    shape = load_polygon(path)
    assert shape.mask.ndim == 2
    assert shape.mask.max() == 255
    assert shape.contour.shape[1] == 2
    assert shape.source_path == path


def test_roundtrip_preserves_shape(tmp_path: Path) -> None:
    # A circle rasterized then re-extracted should fill a similar area.
    path = write_svg(tmp_path / "c.svg", circle(r=1.0))
    shape = load_polygon(path)
    filled_fraction = float(shape.mask.mean()) / 255.0
    # A circle inscribed in its bounding box fills ~pi/4 of the padded canvas.
    assert 0.5 < filled_fraction < 0.75


def test_resolves_transform_and_viewbox(tmp_path: Path) -> None:
    # A rect under a translate+scale transform must be placed accordingly; the
    # loader should fit it to the canvas without error and fill a solid block.
    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100">'
        '<g transform="translate(10,10) scale(2)">'
        '<rect x="0" y="0" width="20" height="10"/></g></svg>'
    )
    path = tmp_path / "t.svg"
    path.write_text(svg, encoding="utf-8")
    shape = load_polygon(path)
    assert shape.mask.max() == 255
    # The transformed rect is 40x20 (2:1); the filled region must be ~twice as
    # wide as tall, confirming transform+viewBox were applied before fitting.
    ys, xs = np.nonzero(shape.mask)
    width = xs.max() - xs.min()
    height = ys.max() - ys.min()
    assert 1.7 < width / height < 2.3


def test_flattens_curves(tmp_path: Path) -> None:
    # A cubic Bezier path must be sampled into a non-empty filled silhouette.
    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg">'
        '<path d="M0,0 C40,80 60,80 100,0 L100,60 L0,60 Z"/></svg>'
    )
    path = tmp_path / "curve.svg"
    path.write_text(svg, encoding="utf-8")
    shape = load_polygon(path, samples=200)
    assert shape.mask.max() == 255
    assert len(shape.contour) > 3


def test_multi_shape_merges_into_one_silhouette(tmp_path: Path) -> None:
    # Two overlapping squares merge; the extracted outer contour covers both.
    left = np.array([[0, 0], [2, 0], [2, 2], [0, 2]], dtype=float)
    right = left + np.array([1.0, 0.0])
    one = write_svg(tmp_path / "one.svg", left)
    merged = write_svg_multi(tmp_path / "merged.svg", [left, right])

    one_fill = float(load_polygon(one).mask.mean())
    merged_fill = float(load_polygon(merged).mask.mean())
    # The merged silhouette fits a wider bbox but still yields one solid shape.
    assert merged_fill > 0.0 and one_fill > 0.0
    assert load_polygon(merged).contour.shape[1] == 2


def test_rejects_dtd_entity_svg(tmp_path: Path) -> None:
    evil = (
        '<?xml version="1.0"?>'
        '<!DOCTYPE lolz [<!ENTITY a "a">]>'
        '<svg xmlns="http://www.w3.org/2000/svg"><rect width="1" height="1"/></svg>'
    )
    path = tmp_path / "evil.svg"
    path.write_text(evil, encoding="utf-8")
    with pytest.raises(ValueError, match="unsafe SVG"):
        load_polygon(path)


def test_rejects_external_entity_svg(tmp_path: Path) -> None:
    evil = (
        '<?xml version="1.0"?>'
        '<!DOCTYPE foo [<!ENTITY ext SYSTEM "file:///etc/passwd">]>'
        '<svg xmlns="http://www.w3.org/2000/svg"><text>&ext;</text></svg>'
    )
    path = tmp_path / "xxe.svg"
    path.write_text(evil, encoding="utf-8")
    with pytest.raises(ValueError, match="unsafe SVG"):
        load_polygon(path)


def test_rejects_malformed_svg(tmp_path: Path) -> None:
    path = tmp_path / "bad.svg"
    path.write_text("<svg><rect", encoding="utf-8")
    with pytest.raises(ValueError, match="malformed SVG"):
        load_polygon(path)


def test_rejects_svg_without_shapes(tmp_path: Path) -> None:
    path = tmp_path / "empty.svg"
    path.write_text('<svg xmlns="http://www.w3.org/2000/svg"></svg>', encoding="utf-8")
    with pytest.raises(ValueError, match="no drawable shapes"):
        load_polygon(path)


def test_skips_zero_length_shapes(tmp_path: Path) -> None:
    # A degenerate (zero-length) polyline is dropped; the real circle still loads.
    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg">'
        '<polyline points="5,5 5,5"/>'
        '<circle cx="50" cy="50" r="20"/></svg>'
    )
    path = tmp_path / "mixed.svg"
    path.write_text(svg, encoding="utf-8")
    shape = load_polygon(path)
    assert shape.mask.max() == 255


def test_rejects_only_zero_length_shapes(tmp_path: Path) -> None:
    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg">'
        '<polyline points="5,5 5,5"/></svg>'
    )
    path = tmp_path / "degenerate.svg"
    path.write_text(svg, encoding="utf-8")
    with pytest.raises(ValueError, match="no drawable shapes"):
        load_polygon(path)


def test_rejects_oversized_svg(tmp_path: Path) -> None:
    path = tmp_path / "huge.svg"
    path.write_bytes(b"<svg>" + b" " * (MAX_SVG_BYTES + 1))
    with pytest.raises(ValueError, match="exceeds"):
        load_polygon(path)


def test_rejects_non_utf8_svg(tmp_path: Path) -> None:
    path = tmp_path / "binary.svg"
    path.write_bytes(b"\xff\xfe<svg/>")
    with pytest.raises(ValueError, match="not valid UTF-8"):
        load_polygon(path)


def test_rejects_too_few_samples(tmp_path: Path) -> None:
    path = write_svg(tmp_path / "c.svg", circle())
    with pytest.raises(ValueError, match="at least 2"):
        load_polygon(path, samples=1)


def test_rejects_unreadable_file(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="cannot read"):
        load_polygon(tmp_path / "does_not_exist.svg")


def test_contour_is_finite(tmp_path: Path) -> None:
    path = write_svg(tmp_path / "c.svg", circle())
    shape = load_polygon(path)
    assert np.all(np.isfinite(shape.contour))
