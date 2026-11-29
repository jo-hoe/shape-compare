"""Visual overlap report for shape-compare results.

Reads the target SVG and the JSON output from ``shape-compare --format json``
and renders a 4-colour overlap panel for each candidate into a self-contained
HTML file.

Both shapes are PCA-normalised, then the candidate is rotated to the angle that
maximises pixel overlap with the target (exhaustive sweep over 360 steps), so
the 4-colour view shows the best achievable alignment -- the same optimisation
the shape-context re-ranker uses.

Colour key:

  * **Green**  (#4ecca3) -- overlap: pixels in *both* target and candidate
  * **Amber**  (#f5a623) -- target only: pixels only in the target
  * **Blue**   (#4a90d9) -- candidate only: pixels only in the candidate
  * **Dark**   (#1a1a2e) -- background: pixels in neither

Usage::

    # 1. Run shape-compare and save JSON
    shape-compare data/targets/outline.svg data/candidates \\
        --top-k 5 --format json --json results.json

    # 2. Build the visual report
    python scripts/visual_report.py data/targets/outline.svg \\
        --json results.json \\
        --candidates-dir data/candidates \\
        --out report.html
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import sys
import webbrowser
from pathlib import Path

import numpy as np
from PIL import Image

# Runtime imports from the installed shapematch package.
from shapematch.config import CANVAS_SIZE, SVG_SAMPLES_PER_SHAPE
from shapematch.geometry import polygon_to_mask, resample_contour
from shapematch.loader import load_polygon

# ---------------------------------------------------------------------------
# Colour constants (RGB tuples)
# ---------------------------------------------------------------------------

_BG = (26, 26, 46)
_AMBER = (245, 166, 35)
_BLUE = (74, 144, 217)
_GREEN = (78, 204, 163)

_RESAMPLE_N = 256   # contour points used for normalisation
_ROT_STEPS = 360    # rotation sweep resolution (1° per step)


# ---------------------------------------------------------------------------
# Core helpers
# ---------------------------------------------------------------------------


def _load_results(json_path: Path) -> list[dict]:  # type: ignore[type-arg]
    """Parse the JSON array produced by ``shape-compare --format json``."""
    return list(json.loads(json_path.read_text(encoding="utf-8")))  # type: ignore[arg-type]


def _count_svg_points(path: Path) -> int:
    """Count the number of coordinate pairs in the first SVG polygon/polyline."""
    import re

    text = path.read_text(encoding="utf-8", errors="replace")
    m = re.search(r'points="([^"]+)"', text)
    return len(m.group(1).strip().split()) if m else 0


def _resolve_candidate(name: str, candidates_dir: Path) -> Path:
    """Return the absolute path for a candidate name from the JSON."""
    p = Path(name)
    resolved = p if p.is_absolute() else candidates_dir / p
    if not resolved.is_file():
        raise FileNotFoundError(f"candidate not found: {resolved}")
    return resolved


def _fix_orientation(contour: np.ndarray) -> np.ndarray:
    """Resolve the PCA 180-degree sign ambiguity for display purposes.

    After PCA-normalisation the shape is centred at the origin but can appear
    upright or upside-down (both are valid eigenvector orientations). We
    canonicalise by flipping 180 degrees when the y-skewness of the contour
    is positive, so the 'heavier' side of the shape consistently ends up below
    the centreline.  This is purely cosmetic -- it has no effect on scoring.
    """
    skew_y = float(np.mean(contour[:, 1] ** 3))
    if skew_y > 0:
        return -contour  # 180-degree flip
    return contour


def _load_contour(path: Path, samples: int) -> np.ndarray:
    """Load an SVG and return its contour fitted to the canvas (no PCA rotation).

    Scale and translate so the shape fills the canvas, but preserve the
    original orientation from the SVG.  Both target and candidates go through
    the same path so they are comparable in the same coordinate frame.
    """
    shape = load_polygon(path, samples)
    return resample_contour(shape.contour, _RESAMPLE_N)


def _load_display_mask(path: Path, samples: int) -> np.ndarray:
    """Return the rasterised mask for a shape (no PCA rotation)."""
    return load_polygon(path, samples).mask


def _rotate_contour(contour: np.ndarray, angle_rad: float) -> np.ndarray:
    """Rotate a centred contour by ``angle_rad`` radians."""
    c, s = np.cos(angle_rad), np.sin(angle_rad)
    rot = np.array([[c, -s], [s, c]], dtype=np.float32)
    return (contour @ rot.T).astype(np.float32)


def _best_rotation_mask(
    target_mask: np.ndarray, cand_contour: np.ndarray
) -> np.ndarray:
    """Rotate ``cand_contour`` to maximise IoU with ``target_mask``.

    Sweeps ``_ROT_STEPS`` angles over 360°, picks the angle with the highest
    intersection-over-union, then returns the rasterised mask at that angle.
    Maximising IoU and maximising raw intersection count are equivalent when
    the mask area is fixed (which it is after normalisation), but IoU is the
    stated scoring objective so we use it directly.
    """
    best_iou = -1.0
    best_mask = polygon_to_mask(cand_contour)
    t = target_mask > 0
    angles = np.linspace(0, 2 * np.pi, _ROT_STEPS, endpoint=False)
    for angle in angles:
        rotated = _rotate_contour(cand_contour, float(angle))
        mask = polygon_to_mask(rotated)
        c = mask > 0
        inter = int(np.count_nonzero(t & c))
        union = int(np.count_nonzero(t | c))
        iou = inter / union if union > 0 else 0.0
        if iou > best_iou:
            best_iou = iou
            best_mask = mask
    return best_mask


def _iou(target_mask: np.ndarray, cand_mask: np.ndarray) -> float:
    """Intersection-over-union of two binary masks."""
    t = target_mask > 0
    c = cand_mask > 0
    inter = int(np.count_nonzero(t & c))
    union = int(np.count_nonzero(t | c))
    return inter / union if union > 0 else 0.0


def _overlap_png_b64(target_mask: np.ndarray, cand_mask: np.ndarray) -> str:
    """Build a 4-colour overlap PNG and return it as a base-64 string."""
    t = target_mask > 0
    c = cand_mask > 0
    target_only = t & ~c
    cand_only = ~t & c
    overlap = t & c

    rgb = np.full((CANVAS_SIZE, CANVAS_SIZE, 3), _BG, dtype=np.uint8)
    rgb[target_only] = _AMBER
    rgb[cand_only] = _BLUE
    rgb[overlap] = _GREEN

    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, "PNG")
    return base64.b64encode(buf.getvalue()).decode()


def _mask_to_png_b64(mask: np.ndarray, colour: tuple[int, int, int]) -> str:
    """Render a single-colour silhouette PNG."""
    rgb = np.full((CANVAS_SIZE, CANVAS_SIZE, 3), _BG, dtype=np.uint8)
    rgb[mask > 0] = colour
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, "PNG")
    return base64.b64encode(buf.getvalue()).decode()


# ---------------------------------------------------------------------------
# HTML assembly
# ---------------------------------------------------------------------------


def _candidate_card(
    rank: int, name: str, iou: float, pts: int, png_b64: str
) -> str:
    return (
        f"<div class='card'>"
        f"<img src='data:image/png;base64,{png_b64}' "
        f"width='{CANVAS_SIZE}' height='{CANVAS_SIZE}'>"
        f"<div class='label'>{name}</div>"
        f"<div class='score'>#{rank}</div>"
        f"<div class='iou'>IoU {iou:.3f}</div>"
        f"<div class='pts'>{pts} pts</div>"
        f"</div>"
    )


def _target_card(name: str, png_b64: str) -> str:
    return (
        f"<div class='card target'>"
        f"<img src='data:image/png;base64,{png_b64}' "
        f"width='{CANVAS_SIZE}' height='{CANVAS_SIZE}'>"
        f"<div class='label'>{name}</div>"
        f"<div class='score'>TARGET</div>"
        f"</div>"
    )


def _build_html(t_card: str, candidate_cards: list[str]) -> str:
    grid = "\n".join([t_card] + candidate_cards)
    return f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<title>Shape Match — Visual Report</title>
<style>
  body {{
    font-family: sans-serif;
    background: #1a1a2e;
    color: #eee;
    margin: 0;
    padding: 24px;
  }}
  h1 {{
    text-align: center;
    color: #e0e0ff;
    margin-bottom: 8px;
  }}
  .legend {{
    display: flex;
    gap: 20px;
    justify-content: center;
    margin-bottom: 24px;
    font-size: 13px;
  }}
  .swatch {{
    display: inline-block;
    width: 14px;
    height: 14px;
    border-radius: 3px;
    vertical-align: middle;
    margin-right: 4px;
  }}
  .grid {{
    display: flex;
    flex-wrap: wrap;
    gap: 20px;
    justify-content: center;
  }}
  .card {{
    background: #16213e;
    border-radius: 10px;
    padding: 12px;
    display: flex;
    flex-direction: column;
    align-items: center;
  }}
  .card.target {{
    border: 2px solid #e94560;
  }}
  .card img {{
    image-rendering: pixelated;
    border-radius: 4px;
  }}
  .label {{
    font-size: 11px;
    color: #aaa;
    margin-top: 8px;
    text-align: center;
    word-break: break-all;
    max-width: {CANVAS_SIZE}px;
  }}
  .score {{
    font-size: 14px;
    font-weight: bold;
    color: #e2b96f;
    margin-top: 4px;
  }}
  .iou {{
    font-size: 13px;
    color: #4ecca3;
    margin-top: 2px;
  }}
  .card.target .score {{
    color: #e94560;
  }}
  .pts {{
    font-size: 11px;
    color: #888;
    margin-top: 2px;
  }}
</style>
</head>
<body>
<h1>Shape Match &mdash; Visual Report</h1>
<div class="legend">
  <span><span class="swatch" style="background:#4ecca3"></span>Overlap</span>
  <span><span class="swatch" style="background:#f5a623"></span>Target only</span>
  <span><span class="swatch" style="background:#4a90d9"></span>Candidate only</span>
</div>
<div class="grid">
{grid}
</div>
</body>
</html>"""


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def run(
    target: Path,
    json_path: Path,
    candidates_dir: Path,
    out: Path,
    samples: int,
    open_browser: bool,
) -> int:
    """Core logic; returns an exit code."""
    if not target.is_file():
        print(f"error: target not found: {target}", file=sys.stderr)
        return 2
    if not json_path.is_file():
        print(f"error: results JSON not found: {json_path}", file=sys.stderr)
        return 2

    results = _load_results(json_path)
    if not results:
        print("error: results JSON is empty", file=sys.stderr)
        return 2

    # Load target once — same mask used for display card AND overlap reference.
    target_mask = _load_display_mask(target, samples)
    t_card = _target_card(target.name, _mask_to_png_b64(target_mask, _AMBER))

    # For each candidate: fit to same canvas scale, sweep rotations to maximise
    # IoU against the target mask, then render the 4-colour overlap.
    entries: list[tuple[float, str, int, str]] = []  # (iou, name, pts, png_b64)
    for entry in results:
        name: str = entry["candidate"]
        try:
            cand_path = _resolve_candidate(name, candidates_dir)
        except FileNotFoundError as exc:
            print(f"warning: {exc} — skipped", file=sys.stderr)
            continue
        cand_contour = _load_contour(cand_path, samples)
        cand_mask = _best_rotation_mask(target_mask, cand_contour)
        png_b64 = _overlap_png_b64(target_mask, cand_mask)
        entries.append((_iou(target_mask, cand_mask), name, _count_svg_points(cand_path), png_b64))

    if not entries:
        print("error: no candidates could be loaded", file=sys.stderr)
        return 2

    entries.sort(key=lambda e: e[0], reverse=True)
    cards = [
        _candidate_card(rank, name, iou, pts, png_b64)
        for rank, (iou, name, pts, png_b64) in enumerate(entries, 1)
    ]

    out.write_text(_build_html(t_card, cards), encoding="utf-8")
    print(f"wrote {out.resolve()}")

    if open_browser:
        webbrowser.open(out.resolve().as_uri())

    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        prog="visual_report",
        description="Render a 4-colour shape-overlap report for shape-compare results.",
    )
    p.add_argument("target", type=Path, help="target SVG file")
    p.add_argument(
        "--json",
        required=True,
        type=Path,
        dest="json_path",
        help="results JSON from shape-compare --format json",
    )
    p.add_argument(
        "--candidates-dir",
        type=Path,
        default=Path("."),
        help="directory containing candidate SVG files (default: cwd)",
    )
    p.add_argument(
        "--out",
        type=Path,
        default=Path("visual_report.html"),
        help="output HTML file (default: visual_report.html)",
    )
    p.add_argument(
        "--samples",
        type=int,
        default=SVG_SAMPLES_PER_SHAPE,
        help=f"SVG curve-flattening samples (default: {SVG_SAMPLES_PER_SHAPE})",
    )
    p.add_argument("--no-open", action="store_true", help="do not open the report in a browser")
    args = p.parse_args(argv)
    return run(
        target=args.target,
        json_path=args.json_path,
        candidates_dir=args.candidates_dir,
        out=args.out,
        samples=args.samples,
        open_browser=not args.no_open,
    )


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
