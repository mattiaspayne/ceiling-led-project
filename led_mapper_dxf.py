"""
Interactive LED mapper for a single SK9822 strip using a DXF layout.

- Interprets DXF units as inches by default (25.4 mm per unit).
- Computes LED XY positions from the DXF (serpentine rows + edge links).
- Lights each LED in order on the strip; you classify it with keys:
    g : mark LED as NOT part of a row (gap/edge) – colored red
    j : mark LED as part of the current row; if coming from a gap/start, a new row begins
    n : start a new row without a gap before the next LED (use when rows touch)
    f : go back one LED to correct a mistake
    q : finish and save JSON (rows only; gaps excluded)
- Rows are colored alternately blue/yellow for visual feedback.

Designed for Raspberry Pi 4 driving SK9822 over SPI at 4 MHz with global dimming.
Run inside your venv:
  python led_mapper_dxf.py --dxf panel_ex.dxf --spacing-mm 100 --mm-per-unit 25.4 --rotate-deg 0
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import termios
import tty
from dataclasses import dataclass
from pathlib import Path
from typing import List, Sequence, Tuple

# Local cache dirs to avoid permission issues.
ROOT = Path(__file__).parent
os.environ.setdefault("MPLCONFIGDIR", str((ROOT / ".matplotlib_cache").resolve()))
os.environ.setdefault("EZDXF_CACHE", str((ROOT / ".ezdxf_cache").resolve()))

import ezdxf

try:
    import spidev  # type: ignore
except Exception:  # noqa: BLE001
    spidev = None

Point = Tuple[float, float]

# LED display colors (B, G, R order for SK9822)
ROW_COLORS = [(255, 120, 0), (0, 220, 255)]  # yellow-ish, blue-ish
GAP_COLOR = (0, 0, 255)  # red in BGR order -> (B,G,R)
CURRENT_COLOR = (255, 255, 255)
UNSEEN_COLOR = (0, 0, 0)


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
        x, y = pt
        candidates = [
            (self.min_x, clamp(y, self.min_y, self.max_y)),  # left
            (self.max_x, clamp(y, self.min_y, self.max_y)),  # right
            (clamp(x, self.min_x, self.max_x), self.min_y),  # bottom
            (clamp(x, self.min_x, self.max_x), self.max_y),  # top
        ]
        return min(candidates, key=lambda p: distance(p, pt))

    def perimeter_param(self, pt: Point) -> float:
        eps = 1e-6
        x, y = pt
        if abs(y - self.max_y) < eps:
            return x - self.min_x
        if abs(x - self.max_x) < eps:
            return self.width + (self.max_y - y)
        if abs(y - self.min_y) < eps:
            return self.width + self.height + (self.max_x - x)
        if abs(x - self.min_x) < eps:
            return 2 * self.width + self.height + (y - self.min_y)
        raise ValueError("Point is not on perimeter")

    def param_to_point(self, param: float) -> Point:
        perim = 2 * (self.width + self.height)
        p = param % perim
        if p <= self.width:
            return (self.min_x + p, self.max_y)
        p -= self.width
        if p <= self.height:
            return (self.max_x, self.max_y - p)
        p -= self.height
        if p <= self.width:
            return (self.max_x - p, self.min_y)
        p -= self.width
        return (self.min_x, self.min_y + p)

    def shortest_perimeter_path(self, start: Point, end: Point) -> List[Point]:
        perim = 2 * (self.width + self.height)
        corners = [0, self.width, self.width + self.height, 2 * self.width + self.height]
        s = self.perimeter_param(start)
        e = self.perimeter_param(end)
        cw_len = (e - s) % perim
        ccw_len = (s - e) % perim

        def cw_path(sa: float, ea: float) -> List[float]:
            if ea >= sa:
                stops = [c for c in corners if sa < c < ea]
                seq = [sa] + stops + [ea]
            else:
                stops = [c for c in corners if c > sa] + [c + perim for c in corners if c <= ea]
                seq = [sa] + stops + [ea + perim]
            return seq

        params = cw_path(s, e) if cw_len <= ccw_len else list(reversed(cw_path(e, s)))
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
    tool = spline.construction_tool()
    seed = [(p[0], p[1]) for p in tool.approximate(200)]
    if len(seed) < 2:
        return seed
    length = sum(distance(seed[i - 1], seed[i]) for i in range(1, len(seed)))
    segments = max(int(length / target_seg_len), 20)
    return [(p[0], p[1]) for p in tool.approximate(segments)]


def place_leds_along_path(path: Sequence[Point], spacing: float, offset: float, include_first: bool) -> Tuple[List[Point], float]:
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
            t = (traveled + step) / seg_len if seg_len else 0
            new_pt = interpolate(prev, pt, t)
            leds.append(new_pt)
            traveled += step
            dist_since_last = 0.0
        dist_since_last += seg_len - traveled
        prev = pt
    return leds, dist_since_last


def extract_rows(modelspace, rotate_rad: float) -> List[List[Point]]:
    rows = []
    for ent in modelspace:
        if ent.dxftype() != "SPLINE":
            continue
        poly = approximate_spline(ent)
        if len(poly) < 2:
            continue
        if rotate_rad:
            poly = [rotate_point(p, rotate_rad) for p in poly]
        avg_y = sum(p[1] for p in poly) / len(poly)
        rows.append((avg_y, poly))
    rows.sort(key=lambda r: -r[0])
    return [r[1] for r in rows]


def make_bbox(lines: List[Tuple[Point, Point]]) -> BoundingBox:
    xs: List[float] = []
    ys: List[float] = []
    for (sx, sy), (ex, ey) in lines:
        xs.extend([sx, ex])
        ys.extend([sy, ey])
    if not xs or not ys:
        raise RuntimeError("No LINE entities for border bounding box.")
    return BoundingBox(min(xs), max(xs), min(ys), max(ys))


def build_edge_path(bbox: BoundingBox, start: Point, end: Point) -> List[Point]:
    s = bbox.project_to_perimeter(start)
    e = bbox.project_to_perimeter(end)
    return bbox.shortest_perimeter_path(s, e)


def to_mm(pt: Point, bbox: BoundingBox, mm_per_unit: float) -> Point:
    x = (pt[0] - bbox.min_x) * mm_per_unit
    y = (bbox.max_y - pt[1]) * mm_per_unit
    return (x, y)


def compute_led_path(dxf_path: Path, spacing_mm: float, mm_per_unit: float, rotate_deg: float) -> List[dict]:
    doc = ezdxf.readfile(str(dxf_path))
    ms = doc.modelspace()
    rotate_rad = math.radians(rotate_deg)

    lines: List[Tuple[Point, Point]] = []
    for ent in ms.query("LINE"):
        lines.append(
            (
                rotate_point((ent.dxf.start.x, ent.dxf.start.y), rotate_rad),
                rotate_point((ent.dxf.end.x, ent.dxf.end.y), rotate_rad),
            )
        )
    bbox = make_bbox(lines)

    rows = extract_rows(ms, rotate_rad)
    if not rows:
        raise RuntimeError("No spline rows found in DXF.")
    # serpentine orientation
    oriented = []
    for idx, row in enumerate(rows):
        l2r = idx % 2 == 0
        if (l2r and row[0][0] > row[-1][0]) or (not l2r and row[0][0] < row[-1][0]):
            row = list(reversed(row))
        oriented.append(row)

    spacing_units = spacing_mm / mm_per_unit
    carry = 0.0
    leds: List[dict] = []
    led_id = 1
    for idx, row in enumerate(oriented):
        pts, carry = place_leds_along_path(row, spacing_units, carry, include_first=(idx == 0))
        for p in pts:
            x_mm, y_mm = to_mm(p, bbox, mm_per_unit)
            leds.append({"id": led_id, "x_mm": x_mm, "y_mm": y_mm, "row_hint": idx})
            led_id += 1
        if idx == len(oriented) - 1:
            break
        edge_path = build_edge_path(bbox, row[-1], oriented[idx + 1][0])
        edge_pts, carry = place_leds_along_path(edge_path, spacing_units, carry, include_first=False)
        for p in edge_pts:
            x_mm, y_mm = to_mm(p, bbox, mm_per_unit)
            leds.append({"id": led_id, "x_mm": x_mm, "y_mm": y_mm, "row_hint": None})
            led_id += 1
    return leds


def getch() -> str:
    """Read a single character without waiting for Enter."""
    fd = sys.stdin.fileno()
    old_settings = termios.tcgetattr(fd)
    try:
        tty.setraw(fd)
        ch = sys.stdin.read(1)
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)
    return ch


def make_frame(color_bgr: Tuple[int, int, int], brightness: int) -> List[int]:
    b, g, r = color_bgr
    brightness = int(clamp(brightness, 0, 31))
    return [0b11100000 | brightness, b & 0xFF, g & 0xFF, r & 0xFF]


def push_colors(spi_dev, colors: List[Tuple[int, int, int]], brightness: int, current_idx: int | None = None):
    if spi_dev is None:
        return  # running on non-Pi; skip hardware output
    data: List[int] = [0x00, 0x00, 0x00, 0x00]
    for idx, color in enumerate(colors):
        br = brightness
        if current_idx is not None and idx == current_idx:
            br = min(31, brightness + 5)
        data.extend(make_frame(color, br))
    data.extend([0xFF, 0xFF, 0xFF, 0xFF])
    spi_dev.xfer2(data)


def build_output(rows: List[List[int]], leds: List[dict]) -> dict:
    out_rows = []
    for r_idx, led_indices in enumerate(rows):
        row_leds = []
        for idx in led_indices:
            led = leds[idx]
            row_leds.append({"id": led["id"], "x_mm": led["x_mm"], "y_mm": led["y_mm"]})
        out_rows.append({"row_index": r_idx, "direction": "user", "leds": row_leds})
    return {
        "metadata": {
            "source": "interactive_mapping",
            "note": "Rows mapped manually; gaps excluded.",
            "total_leds": sum(len(r) for r in rows),
        },
        "rows": out_rows,
        "edge_links": [],
    }


def run_mapper(args: argparse.Namespace) -> None:
    leds = compute_led_path(args.dxf, args.spacing_mm, args.mm_per_unit, args.rotate_deg)
    print(f"Loaded {len(leds)} LEDs from {args.dxf}")
    print("Controls: g=gap (red), j=row (blue/yellow), n=new row, f=back, q=save+quit")

    if spidev is not None:
        spi = spidev.SpiDev()
        spi.open(args.spi_bus, args.spi_device)
        spi.max_speed_hz = 4_000_000
    else:
        spi = None
        print("spidev not available; running in dry-run mode (no LEDs driven).")

    colors = [UNSEEN_COLOR for _ in leds]
    classifications: List[str] = ["?" for _ in leds]  # "g" gap, "r" row, "?" unknown
    rows: List[List[int]] = []
    current_row: int | None = None
    idx = 0

    def refresh():
        vis_colors: List[Tuple[int, int, int]] = []
        for i, cls in enumerate(classifications):
            if cls == "g":
                vis_colors.append(GAP_COLOR)
            elif cls == "r":
                # find row index containing i
                r_idx = None
                for ri, rlist in enumerate(rows):
                    if i in rlist:
                        r_idx = ri
                        break
                if r_idx is None:
                    vis_colors.append(UNSEEN_COLOR)
                else:
                    vis_colors.append(ROW_COLORS[r_idx % 2])
            else:
                vis_colors.append(UNSEEN_COLOR)
        push_colors(spi, vis_colors, brightness=args.brightness, current_idx=idx if idx < len(leds) else None)

    refresh()
    while True:
        status = f"[{idx+1}/{len(leds)}] g=gap | j=row | n=new row | f=back | q=save+quit"
        print(status)
        ch = getch()
        if ch.lower() == "q":
            out = build_output(rows, leds)
            args.json.write_text(json.dumps(out, indent=2))
            print(f"Saved mapping to {args.json}")
            break
        if ch.lower() == "f":
            if idx > 0:
                idx -= 1
                # remove classification for idx
                if classifications[idx] == "g":
                    classifications[idx] = "?"
                elif classifications[idx] == "r":
                    # remove from its row
                    for rlist in rows:
                        if idx in rlist:
                            rlist.remove(idx)
                    classifications[idx] = "?"
                    # prune empty rows
                    rows[:] = [r for r in rows if r]
                    if not rows:
                        current_row = None
                refresh()
            continue

        if idx >= len(leds):
            print("All LEDs processed. Press q to save.")
            continue

        if ch.lower() == "n":
            current_row = None
            print("Starting a new row on next 'j'.")
            continue

        if ch.lower() == "g":
            classifications[idx] = "g"
            idx += 1
            current_row = None  # next j starts new row
            refresh()
            continue

        if ch.lower() == "j":
            if current_row is None:
                rows.append([])
                current_row = len(rows) - 1
            classifications[idx] = "r"
            rows[current_row].append(idx)
            idx += 1
            refresh()
            continue

        # Unknown key: ignore
        print(f"Ignored key: {repr(ch)}")
        refresh()

    # turn off LEDs at end
    push_colors(spi, [(0, 0, 0) for _ in leds], brightness=0)
    if spi:
        spi.close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Interactive LED mapper for SK9822 strip using a DXF layout.")
    parser.add_argument("--dxf", type=Path, default=Path("panel_ex.dxf"), help="DXF file path.")
    parser.add_argument("--spacing-mm", type=float, default=100.0, help="LED spacing in mm (default 100).")
    parser.add_argument("--mm-per-unit", type=float, default=25.4, help="How many mm per DXF unit (25.4=inches).")
    parser.add_argument("--rotate-deg", type=float, default=0.0, help="Rotate DXF geometry clockwise before mapping.")
    parser.add_argument("--json", type=Path, default=Path("led_mapping_manual.json"), help="Output JSON path.")
    parser.add_argument("--spi-bus", type=int, default=0, help="SPI bus (default 0).")
    parser.add_argument("--spi-device", type=int, default=0, help="SPI device (default 0).")
    parser.add_argument("--brightness", type=int, default=10, help="Global brightness (0-31).")
    return parser.parse_args()


def main():
    args = parse_args()
    run_mapper(args)


if __name__ == "__main__":
    main()
