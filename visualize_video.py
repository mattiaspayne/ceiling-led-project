"""
Video-to-LED visualizer.

- Loads LED positions from led_mapping.json (rows + edge links).
- Rotates the layout 90 degrees to portrait, with black background.
- Lets the user pick a video file and plays it mapped onto the LEDs.
- Designed to run inside the project's virtual environment.
"""

from __future__ import annotations

import json
import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox

import cv2
import numpy as np

DEFAULT_MAPPING = Path("led_mapping.json")
# Smaller canvas so controls stay visible on typical screens.
CANVAS_W, CANVAS_H = 700, 1000
LED_DIAMETER = 8


def load_mapping(path: Path, include_edges: bool = False) -> list[dict]:
    data = json.loads(path.read_text())
    leds = []
    for row in data.get("rows", []):
        leds.extend(row.get("leds", []))
    if include_edges:
        for link in data.get("edge_links", []):
            leds.extend(link.get("leds", []))
    if not leds:
        raise ValueError("No LEDs found in mapping.")
    return leds


def rotate_clockwise(pts: np.ndarray, width: float) -> np.ndarray:
    """Rotate 90° clockwise around the top-left origin."""
    x = pts[:, 0]
    y = pts[:, 1]
    return np.column_stack((y, width - x))


def normalize_positions(pts: np.ndarray) -> tuple[np.ndarray, dict]:
    min_x, min_y = pts.min(axis=0)
    max_x, max_y = pts.max(axis=0)
    width = max_x - min_x
    height = max_y - min_y
    if width == 0 or height == 0:
        raise ValueError("Invalid layout dimensions.")
    norm = (pts - np.array([min_x, min_y])) / np.array([width, height])
    meta = {"width": width, "height": height, "min_x": min_x, "min_y": min_y}
    return norm, meta


class VisualizerApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        root.title("LED Video Visualizer")

        # Controls on top so they stay visible even on smaller screens.
        ctrl = tk.Frame(root)
        ctrl.grid(row=0, column=0, sticky="ew", padx=10, pady=(10, 5))
        ctrl.columnconfigure((0, 1, 2, 3), weight=1)

        self.load_map_btn = tk.Button(ctrl, text="Load Mapping", command=self.load_mapping_file)
        self.load_vid_btn = tk.Button(ctrl, text="Load Video", command=self.load_video_file)
        self.start_btn = tk.Button(ctrl, text="Start", command=self.start_playback, state=tk.DISABLED)
        self.stop_btn = tk.Button(ctrl, text="Stop", command=self.stop_playback, state=tk.DISABLED)

        self.load_map_btn.grid(row=0, column=0, sticky="ew", padx=5)
        self.load_vid_btn.grid(row=0, column=1, sticky="ew", padx=5)
        self.start_btn.grid(row=0, column=2, sticky="ew", padx=5)
        self.stop_btn.grid(row=0, column=3, sticky="ew", padx=5)

        self.canvas = tk.Canvas(root, width=CANVAS_W, height=CANVAS_H, bg="black", highlightthickness=0)
        self.canvas.grid(row=1, column=0, padx=10, pady=10)

        self.status_var = tk.StringVar(value="Load a mapping and a video to begin.")
        tk.Label(root, textvariable=self.status_var, anchor="w").grid(
            row=2, column=0, sticky="ew", padx=10, pady=(0, 10)
        )

        self.mapping_path: Path | None = None
        self.video_path: Path | None = None
        self.led_canvas_items: list[int] = []
        self.norm_positions: np.ndarray | None = None
        self.layout_meta: dict | None = None

        self.cap: cv2.VideoCapture | None = None
        self.playing = False
        self.frame_thread: threading.Thread | None = None

        # Auto-load default mapping if present.
        if DEFAULT_MAPPING.exists():
            try:
                self.init_leds(DEFAULT_MAPPING)
                self.status_var.set(f"Loaded mapping: {DEFAULT_MAPPING}")
            except Exception as exc:  # noqa: BLE001
                self.status_var.set(f"Failed to load default mapping: {exc}")

    def load_mapping_file(self) -> None:
        path_str = filedialog.askopenfilename(filetypes=[("JSON Files", "*.json"), ("All Files", "*.*")])
        if not path_str:
            return
        path = Path(path_str)
        try:
            self.init_leds(path)
            self.status_var.set(f"Loaded mapping: {path}")
        except Exception as exc:  # noqa: BLE001
            messagebox.showerror("Error", f"Failed to load mapping: {exc}")

    def init_leds(self, path: Path) -> None:
        # Only map LEDs that belong to rows; edge connectors are intentionally excluded.
        leds = load_mapping(path, include_edges=False)
        pts = np.array([[led["x_mm"], led["y_mm"]] for led in leds], dtype=float)

        # Rotate to portrait (clockwise).
        orig_width = pts[:, 0].max()
        rotated_pts = rotate_clockwise(pts, orig_width)
        norm, meta = normalize_positions(rotated_pts)

        self.mapping_path = path
        self.norm_positions = norm
        self.layout_meta = meta
        self._render_leds()
        self.enable_start_if_ready()

    def load_video_file(self) -> None:
        path_str = filedialog.askopenfilename(filetypes=[("Video Files", "*.*")])
        if not path_str:
            return
        path = Path(path_str)
        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            messagebox.showerror("Error", "Unable to open video file.")
            return
        self.video_path = path
        if self.cap:
            self.cap.release()
        self.cap = cap
        self.status_var.set(f"Video loaded: {path}")
        self.enable_start_if_ready()

    def enable_start_if_ready(self) -> None:
        ready = self.mapping_path is not None and self.cap is not None
        self.start_btn.config(state=tk.NORMAL if ready else tk.DISABLED)

    def _render_leds(self) -> None:
        self.canvas.delete("all")
        self.led_canvas_items.clear()
        if self.norm_positions is None or self.layout_meta is None:
            return
        w, h = self.layout_meta["width"], self.layout_meta["height"]
        scale = min(CANVAS_W / w, CANVAS_H / h)
        offset_x = (CANVAS_W - w * scale) / 2
        offset_y = (CANVAS_H - h * scale) / 2

        for x_norm, y_norm in self.norm_positions:
            x = offset_x + x_norm * w * scale
            y = offset_y + y_norm * h * scale
            r = LED_DIAMETER / 2
            cid = self.canvas.create_oval(x - r, y - r, x + r, y + r, fill="#333333", outline="")
            self.led_canvas_items.append(cid)

    def start_playback(self) -> None:
        if not self.cap or self.norm_positions is None:
            return
        if self.playing:
            return
        self.playing = True
        self.start_btn.config(state=tk.DISABLED)
        self.stop_btn.config(state=tk.NORMAL)
        self.status_var.set(f"Playing: {self.video_path}")
        self.frame_thread = threading.Thread(target=self._play_loop, daemon=True)
        self.frame_thread.start()

    def stop_playback(self) -> None:
        self.playing = False
        self.stop_btn.config(state=tk.DISABLED)
        self.start_btn.config(state=tk.NORMAL if self.cap else tk.DISABLED)

    def _play_loop(self) -> None:
        assert self.cap is not None
        assert self.norm_positions is not None
        frame_delay_ms = int(1000 / max(self.cap.get(cv2.CAP_PROP_FPS) or 30, 1))

        while self.playing:
            ret, frame = self.cap.read()
            if not ret:
                # Loop video
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ret, frame = self.cap.read()
                if not ret:
                    self.playing = False
                    break

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            h, w, _ = rgb.shape

            xs = np.clip((self.norm_positions[:, 0] * (w - 1)).astype(int), 0, w - 1)
            ys = np.clip((self.norm_positions[:, 1] * (h - 1)).astype(int), 0, h - 1)
            colors = rgb[ys, xs]

            def update_canvas():
                for cid, color in zip(self.led_canvas_items, colors):
                    r, g, b = color
                    self.canvas.itemconfig(cid, fill=f"#{r:02x}{g:02x}{b:02x}")

            self.root.after(0, update_canvas)
            time.sleep(frame_delay_ms / 1000.0)

        self.root.after(0, self.stop_playback)


def main() -> None:
    root = tk.Tk()
    app = VisualizerApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
