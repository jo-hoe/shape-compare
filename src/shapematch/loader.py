"""The single input path: an SVG file to a :class:`Shape`.

The app accepts exactly one format and performs no normalization across formats.
SVG is parsed defensively because input is untrusted:

* the raw text is first validated with :mod:`defusedxml`, which rejects DTDs,
  internal/external entities, and external references (XXE, billion-laughs) *before*
  any geometry parser runs;
* the file size is capped to avoid pathological documents;
* geometry is then read with :mod:`svgelements`, which resolves ``transform`` /
  ``viewBox`` and flattens every element (rect, circle, path with curves/arcs) to
  points through one code path.

Every drawable shape in the document is sampled and filled into a single
silhouette, so a multi-shape drawing collapses to one outer contour -- the same
one-ring :class:`Shape` the rest of the pipeline expects.
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import Protocol

import numpy as np
from defusedxml import ElementTree as DefusedET
from defusedxml.common import DefusedXmlException
from svgelements import SVG
from svgelements import Path as SvgPath
from svgelements import Shape as SvgShape

from .config import MAX_SVG_BYTES, SVG_SAMPLES_PER_SHAPE
from .geometry import mask_to_contour, polygons_to_mask
from .types import Shape


class PolygonLoader(Protocol):
    """Extension point: anything that turns a file path into a :class:`Shape`."""

    def __call__(self, path: Path, samples: int = ...) -> Shape: ...


def load_polygon(path: Path, samples: int = SVG_SAMPLES_PER_SHAPE) -> Shape:
    """Load an SVG file and return a normalized :class:`Shape`.

    Every drawable shape in the document is flattened to ``samples`` points and
    merged into one filled mask; the canonical outer contour is re-extracted from
    that mask, guaranteeing the mask and contour are always consistent.

    Raises:
        ValueError: If the file is unreadable, too large, unsafe/malformed XML, or
            contains no drawable shape.
    """
    text = _read_svg_text(path)
    _assert_safe_xml(text)
    polygons = _svg_to_polygons(text, samples)
    mask = polygons_to_mask(polygons)
    contour = mask_to_contour(mask)
    return Shape(mask=mask, contour=contour, source_path=path)


def _read_svg_text(path: Path) -> str:
    """Read ``path`` as UTF-8 text, enforcing the size cap."""
    try:
        raw = path.read_bytes()
    except OSError as exc:
        raise ValueError(f"cannot read {path}: {exc}") from exc
    if len(raw) > MAX_SVG_BYTES:
        raise ValueError(f"{path}: SVG exceeds {MAX_SVG_BYTES} bytes")
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(f"{path}: SVG is not valid UTF-8: {exc}") from exc


def _assert_safe_xml(text: str) -> None:
    """Reject DTDs, entities, and external references before geometry parsing."""
    try:
        DefusedET.fromstring(
            text, forbid_dtd=True, forbid_entities=True, forbid_external=True
        )
    except DefusedXmlException as exc:
        raise ValueError(f"unsafe SVG rejected: {exc}") from exc
    except DefusedET.ParseError as exc:
        raise ValueError(f"malformed SVG: {exc}") from exc


def _svg_to_polygons(text: str, samples: int) -> list[np.ndarray]:
    """Flatten every drawable shape in the SVG to an ``(N, 2)`` point ring."""
    if samples < 2:
        raise ValueError(f"samples must be at least 2, got {samples}")
    document = SVG.parse(io.StringIO(text))
    candidates = (
        _shape_to_ring(element, samples)
        for element in document.elements()
        if isinstance(element, SvgShape)
    )
    rings = [ring for ring in candidates if ring is not None]
    if not rings:
        raise ValueError("no drawable shapes in SVG")
    return rings


def _shape_to_ring(shape: SvgShape, samples: int) -> np.ndarray | None:
    """Sample a single SVG shape into a point ring, or ``None`` if degenerate."""
    path = SvgPath(shape)
    if path.length() == 0:
        return None
    points = [path.point(i / (samples - 1)) for i in range(samples)]
    ring = np.array([[float(p.x), float(p.y)] for p in points], dtype=np.float32)
    if not np.all(np.isfinite(ring)):  # pragma: no cover - defensive guard
        return None
    return ring
