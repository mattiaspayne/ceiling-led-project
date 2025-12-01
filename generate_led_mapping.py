"""
Generate LED mapping from a DXF file containing a rectangular border and spline rows.

- The top-left corner of the outer rectangle becomes the origin (0,0).
- LEDs are placed along the spline rows in a serpentine (left-to-right, right-to-left) order.
- Spacing is configurable (default 100 mm).
- Connectors that run along the rectangle edges are added to keep a single continuous strip.
- Edge LEDs are reported separately from row LEDs.

Outputs:
- JSON mapping with per-row LEDs, edge connectors, and metadata.
- Optional PNG visualization overlaying LEDs on the DXF.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Sequence, Tuple

# Ensure cache directories are writable inside the project folder.
ROOT = Path(__file__).parent
os.environ.setdefault("MPLCONFIGDIR", str((ROOT / ".matplotlib_cache").resolve()))
os.environ.setdefault("EZDXF_CACHE", str((ROOT / ".ezdxf_cache").resolve()))

for cache_dir in (Path(os.environ["MPLCONFIGDIR"]), Path(os.environ["EZDXF_CACHE"])):
    cache_dir.mkdir(parents=True, exist_ok=True)

import ezdxf
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


Point = Tuple[float, float]


@dataclass
class BoundingBox:
    min_x: float
    max_x: float
    min_y: float
    max_y: float

    @property
    def width(self) -> float:
        return self.max_x - self.min_x

    @property
    def height(self) -> float:
        return self.max_y - self.min_y

    def project_to_perimeter(self, pt: Point) -> Point:
        """Snap a point to the nearest spot on the rectangle perimeter."""
        x, y = pt
        candidates = [
            (self.min_x, clamp(y, self.min_y, self.max_y)),  # left
            (self.max_x, clamp(y, self.min_y, self.max_y)),  # right
            (clamp(x, self.min_x, self.max_x), self.min_y),  # bottom
            (clamp(x, self.min_x, self.max_x), self.max_y),  # top
        ]
        return min(candidates, key=lambda p: distance(p, pt))

    def perimeter_param(self, pt: Point) -> float:
        """
        Map a point on the perimeter to a distance parameter (clockwise) starting at top-left.
        Assumes the point lies on the perimeter already.
        """
        eps = 1e-6
        x, y = pt
        if abs(y - self.max_y) < eps:  # top
            return x - self.min_x
        if abs(x - self.max_x) < eps:  # right
            return self.width + (self.max_y - y)
        if abs(y - self.min_y) < eps:  # bottom
            return self.width + self.height + (self.max_x - x)
        if abs(x - self.min_x) < eps:  # left
            return 2 * self.width + self.height + (y - self.min_y)
        raise ValueError("Point is not on perimeter")

    def param_to_point(self, param: float) -> Point:
        """Inverse of perimeter_param; param is distance from top-left going clockwise."""
        p = param % (2 * (self.width + self.height))
        if p <= self.width:
            return (self.min_x + p, self.max_y)  # top
        p -= self.width
        if p <= self.height:
            return (self.max_x, self.max_y - p)  # right
        p -= self.height
        if p <= self.width:
            return (self.max_x - p, self.min_y)  # bottom
        p -= self.width
        return (self.min_x, self.min_y + p)  # left

    def shortest_perimeter_path(self, start: Point, end: Point) -> List[Point]:
        """Return perimeter polyline (including start/end) following the shorter of CW/CCW."""
        perim = 2 * (self.width + self.height)
        corners = [0, self.width, self.width + self.height, 2 * self.width + self.height]

        s = self.perimeter_param(start)
        e = self.perimeter_param(end)
        cw_len = (e - s) % perim
        ccw_len = (s - e) % perim

        def cw_path(s_param: float, e_param: float) -> List[float]:
            if e_param >= s_param:
                stops = [c for c in corners if s_param < c < e_param]
                seq = [s_param] + stops + [e_param]
            else:  # wrap
                stops = [c for c in corners if c > s_param] + [c + perim for c in corners if c <= e_param]
                seq = [s_param] + stops + [e_param + perim]
            return seq

        if cw_len <= ccw_len:
            params = cw_path(s, e)
        else:
            # CCW from s to e equals CW from e to s, reversed
            params = list(reversed(cw_path(e, s)))

        return [self.param_to_point(p) for p in params]


def clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, val))


def distance(a: Point, b: Point) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def interpolate(a: Point, b: Point, t: float) -> Point:
    return (a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t)


def rotate_point(pt: Point, angle_rad: float) -> Point:
    if angle_rad == 0:
        return pt
    x, y = pt
    c = math.cos(angle_rad)
    s = math.sin(angle_rad)
    return (x * c - y * s, x * s + y * c)


def approximate_spline(spline, target_seg_len: float = 1.0) -> List[Point]:
    """Approximate a spline into a polyline with roughly uniform segment lengths."""
    tool = spline.construction_tool()
    seed = [(p[0], p[1]) for p in tool.approximate(200)]
    if len(seed) < 2:
        return seed
    length = polyline_length(seed)
    segments = max(int(length / target_seg_len), 20)
    return [(p[0], p[1]) for p in tool.approximate(segments)]


def polyline_length(path: Sequence[Point]) -> float:
    return sum(distance(path[i - 1], path[i]) for i in range(1, len(path)))


def place_leds_along_path(
    path: Sequence[Point], spacing: float, offset: float, include_first: bool = False
) -> Tuple[List[Point], float]:
    """
    Place LEDs along a path.

    offset: distance already traveled since the last LED when entering the path.
    include_first: if True and offset == 0, force an LED at path[0].
    Returns (led_points, trailing_distance_from_last_led_to_path_end).
    """
    if len(path) < 2:
        return (list(path) if include_first else [], offset)

    leds: List[Point] = []
    dist_since_last = offset

    if include_first and offset == 0:
        leds.append(path[0])
        dist_since_last = 0.0

    prev = path[0]
    for pt in path[1:]:
        seg_len = distance(prev, pt)
        traveled = 0.0
        while dist_since_last + (seg_len - traveled) >= spacing - 1e-9:
            step = spacing - dist_since_last
            t = (traveled + step) / seg_len if seg_len != 0 else 0
            new_pt = interpolate(prev, pt, t)
            leds.append(new_pt)
            traveled += step
            dist_since_last = 0.0
        dist_since_last += seg_len - traveled
        prev = pt

    return leds, dist_since_last


def extract_rows(modelspace, rotate_rad: float = 0.0) -> List[dict]:
    """Pull spline rows from the DXF and sort top-to-bottom."""
    rows = []
    for entity in modelspace:
        if entity.dxftype() != "SPLINE":
            continue
        poly = approximate_spline(entity)
        if len(poly) < 2:
            continue
        if rotate_rad:
            poly = [rotate_point(p, rotate_rad) for p in poly]
        avg_y = sum(p[1] for p in poly) / len(poly)
        rows.append({"poly": poly, "avg_y": avg_y})
    rows.sort(key=lambda r: -r["avg_y"])
    return rows


def orient_rows_serpentine(rows: List[dict]) -> None:
    """Reverse polylines as needed so serpentine order alternates left/right."""
    for idx, row in enumerate(rows):
        left_to_right = idx % 2 == 0
        start_x, end_x = row["poly"][0][0], row["poly"][-1][0]
        if (left_to_right and start_x > end_x) or (not left_to_right and start_x < end_x):
            row["poly"].reverse()
        row["direction"] = "L2R" if left_to_right else "R2L"


def make_bbox(lines: List[Tuple[Point, Point]]) -> BoundingBox:
    xs: List[float] = []
    ys: List[float] = []
    for (sx, sy), (ex, ey) in lines:
        xs.extend([sx, ex])
        ys.extend([sy, ey])
    if not xs or not ys:
        raise RuntimeError("Could not derive bounding box from LINE entities.")
    return BoundingBox(min(xs), max(xs), min(ys), max(ys))


def build_edge_path(bbox: BoundingBox, start: Point, end: Point) -> List[Point]:
    """Create a polyline along the rectangle edges between two points."""
    start_on_edge = bbox.project_to_perimeter(start)
    end_on_edge = bbox.project_to_perimeter(end)
    return bbox.shortest_perimeter_path(start_on_edge, end_on_edge)


def to_output_coords(pt: Point, bbox: BoundingBox, mm_per_unit: float) -> Point:
    """
    Convert drawing units to mm relative to top-left origin, Y increasing downward.
    """
    x = (pt[0] - bbox.min_x) * mm_per_unit
    y = (bbox.max_y - pt[1]) * mm_per_unit
    return (x, y)


def generate_mapping(
    dxf_path: Path,
    spacing_mm: float,
    mm_per_unit: float,
    image_path: Path | None,
    json_path: Path,
    rotate_deg: float,
) -> None:
    doc = ezdxf.readfile(str(dxf_path))
    modelspace = doc.modelspace()

    rotate_rad = math.radians(rotate_deg)

    lines: List[Tuple[Point, Point]] = []
    for ent in modelspace.query("LINE"):
        start = rotate_point((ent.dxf.start.x, ent.dxf.start.y), rotate_rad)
        end = rotate_point((ent.dxf.end.x, ent.dxf.end.y), rotate_rad)
        lines.append((start, end))

    bbox = make_bbox(lines)

    rows = extract_rows(modelspace, rotate_rad=rotate_rad)
    if not rows:
        raise RuntimeError("No spline rows found in DXF.")
    orient_rows_serpentine(rows)

    spacing_units = spacing_mm / mm_per_unit

    led_id = 1
    carry = 0.0  # distance from last LED to current path start
    row_outputs = []
    edge_links = []

    for idx, row in enumerate(rows):
        leds, carry = place_leds_along_path(row["poly"], spacing_units, carry, include_first=(idx == 0))

        row_leds = []
        for pt in leds:
            row_leds.append(
                {
                    "id": led_id,
                    "x_mm": to_output_coords(pt, bbox, mm_per_unit)[0],
                    "y_mm": to_output_coords(pt, bbox, mm_per_unit)[1],
                }
            )
            led_id += 1

        row_outputs.append(
            {
                "row_index": idx,
                "direction": row["direction"],
                "leds": row_leds,
            }
        )

        if idx == len(rows) - 1:
            break

        conn_path = build_edge_path(bbox, row["poly"][-1], rows[idx + 1]["poly"][0])
        edge_leds, carry = place_leds_along_path(conn_path, spacing_units, carry, include_first=False)
        conn_leds = []
        for pt in edge_leds:
            conn_leds.append(
                {
                    "id": led_id,
                    "x_mm": to_output_coords(pt, bbox, mm_per_unit)[0],
                    "y_mm": to_output_coords(pt, bbox, mm_per_unit)[1],
                }
            )
            led_id += 1

        edge_links.append(
            {
                "from_row": idx,
                "to_row": idx + 1,
                "leds": conn_leds,
            }
        )

    mapping = {
        "metadata": {
            "source": str(dxf_path),
            "spacing_mm": spacing_mm,
            "mm_per_dxf_unit": mm_per_unit,
            "origin": {"x_mm": 0, "y_mm": 0, "description": "Top-left corner of outer rectangle"},
            "total_leds": led_id - 1,
        },
        "rows": row_outputs,
        "edge_links": edge_links,
    }

    json_path.write_text(json.dumps(mapping, indent=2))

    if image_path:
        render_visualization(modelspace, bbox, rows, row_outputs, edge_links, image_path, mm_per_unit)


def render_visualization(
    modelspace, bbox: BoundingBox, rows: List[dict], row_outputs, edge_links, image_path: Path, mm_per_unit: float
):
    fig, ax = plt.subplots(figsize=(10, 14))

    # Draw outer rectangle
    rect_xs = [bbox.min_x, bbox.max_x, bbox.max_x, bbox.min_x, bbox.min_x]
    rect_ys = [bbox.max_y, bbox.max_y, bbox.min_y, bbox.min_y, bbox.max_y]
    ax.plot(rect_xs, rect_ys, color="#888888", linewidth=1.0, label="Border")

    # Draw raw rows
    row_colors = ["#4A90E2", "#5AA9FF"]
    for idx, row in enumerate(rows):
        xs = [p[0] for p in row["poly"]]
        ys = [p[1] for p in row["poly"]]
        ax.plot(xs, ys, color=row_colors[idx % 2], linewidth=1.2, alpha=0.7)

    # Plot LEDs: rows in red, connectors in grey
    for row in row_outputs:
        xs = [bbox.min_x + (p["x_mm"] / mm_per_unit) for p in row["leds"]]
        ys = [bbox.max_y - (p["y_mm"] / mm_per_unit) for p in row["leds"]]
        ax.scatter(xs, ys, color="#D62728", s=16, zorder=5)

    for link in edge_links:
        xs = [bbox.min_x + (p["x_mm"] / mm_per_unit) for p in link["leds"]]
        ys = [bbox.max_y - (p["y_mm"] / mm_per_unit) for p in link["leds"]]
        ax.scatter(xs, ys, color="#999999", s=14, zorder=4)
        if xs and ys:
            ax.plot(xs, ys, color="#999999", linewidth=1.0, alpha=0.6, zorder=3)

    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("DXF units")
    ax.set_ylabel("DXF units (Y inverted for top-left origin)")
    ax.set_title("LED layout over DXF")
    ax.invert_yaxis()
    ax.grid(True, linestyle="--", linewidth=0.3, alpha=0.4)
    fig.tight_layout()
    fig.savefig(image_path, dpi=200)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate LED mapping and visualization from a DXF panel layout.")
    parser.add_argument("--dxf", type=Path, default=Path("panel_ex.dxf"), help="Path to DXF file.")
    parser.add_argument(
        "--spacing-mm", type=float, default=100.0, help="LED spacing in millimeters (default: 100mm)."
    )
    parser.add_argument(
        "--mm-per-unit",
        type=float,
        default=25.4,
        help="How many millimeters each DXF unit represents (25.4 assumes the DXF is in inches).",
    )
    parser.add_argument("--json", type=Path, default=Path("led_mapping.json"), help="Path to output JSON file.")
    parser.add_argument(
        "--image",
        type=Path,
        default=Path("led_visualization.png"),
        help="Path to save PNG visualization (omit to skip).",
    )
    parser.add_argument(
        "--rotate-deg",
        type=float,
        default=0.0,
        help="Rotate the DXF geometry by this many degrees clockwise before mapping (e.g. 90 for portrait).",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    image_path = args.image if args.image else None
    generate_mapping(args.dxf, args.spacing_mm, args.mm_per_unit, image_path, args.json, args.rotate_deg)
    print(f"Wrote {args.json}")
    if image_path:
        print(f"Wrote {image_path}")


if __name__ == "__main__":
    main()
