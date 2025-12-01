"""
Interactive HEIC dewarper:
- Open a HEIC (or any PIL-supported image).
- Drag the four corner handles around the target rectangle inside the image.
- Export the perspective-corrected crop to a JPEG.

Run inside the project virtual environment:
  python dewarp_heic.py
"""

from __future__ import annotations

import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox

import cv2
import numpy as np
from PIL import Image, ImageTk

try:
    import pillow_heif

    pillow_heif.register_heif_opener()
except Exception:
    # pillow-heif is in requirements.txt; load failure will be shown when opening HEIC.
    pillow_heif = None


HANDLE_RADIUS = 6
HANDLE_COLOR = "#ff5722"
LINE_COLOR = "#00bcd4"


def load_image(path: Path) -> Image.Image:
    try:
        img = Image.open(path)
        img.load()
        return img.convert("RGB")
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(f"Failed to load image: {exc}") from exc


def pil_to_cv(img: Image.Image) -> np.ndarray:
    return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)


def compute_warp(src_pts: np.ndarray, img: np.ndarray) -> np.ndarray:
    (tl, tr, br, bl) = src_pts
    width_top = np.linalg.norm(tr - tl)
    width_bottom = np.linalg.norm(br - bl)
    max_width = int(max(width_top, width_bottom))

    height_left = np.linalg.norm(bl - tl)
    height_right = np.linalg.norm(br - tr)
    max_height = int(max(height_left, height_right))

    dst_pts = np.array(
        [[0, 0], [max_width - 1, 0], [max_width - 1, max_height - 1], [0, max_height - 1]], dtype="float32"
    )
    M = cv2.getPerspectiveTransform(src_pts.astype("float32"), dst_pts)
    return cv2.warpPerspective(img, M, (max_width, max_height))


class DewarpApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        root.title("HEIC Dewarper")

        self.canvas = tk.Canvas(root, width=900, height=700, bg="#111")
        self.canvas.grid(row=0, column=0, columnspan=4, padx=10, pady=10)

        self.open_btn = tk.Button(root, text="Open HEIC/JPEG...", command=self.open_image)
        self.export_btn = tk.Button(root, text="Export JPEG", command=self.export, state=tk.DISABLED)
        self.reset_btn = tk.Button(root, text="Reset Handles", command=self.reset_handles, state=tk.DISABLED)
        self.quit_btn = tk.Button(root, text="Quit", command=root.quit)

        self.open_btn.grid(row=1, column=0, padx=5, pady=5, sticky="ew")
        self.export_btn.grid(row=1, column=1, padx=5, pady=5, sticky="ew")
        self.reset_btn.grid(row=1, column=2, padx=5, pady=5, sticky="ew")
        self.quit_btn.grid(row=1, column=3, padx=5, pady=5, sticky="ew")

        self.status_var = tk.StringVar(value="Open an image to begin.")
        tk.Label(root, textvariable=self.status_var, anchor="w").grid(
            row=2, column=0, columnspan=4, padx=10, pady=(0, 10), sticky="ew"
        )

        self.img_tk = None
        self.img_pil: Image.Image | None = None
        self.img_cv: np.ndarray | None = None
        self.scale = 1.0
        self.offset = (0, 0)

        self.handles = []  # list of (x,y) in image coords
        self.handle_items: list[int] = []
        self.line_item: int | None = None
        self.dragging_idx: int | None = None

        self.canvas.bind("<Button-1>", self.on_click)
        self.canvas.bind("<B1-Motion>", self.on_drag)
        self.canvas.bind("<ButtonRelease-1>", self.on_release)

    def open_image(self) -> None:
        file_path = filedialog.askopenfilename(
            filetypes=[
                ("Apple/HEIF + common", "*.heic *.HEIC *.heif *.HEIF *.heics *.HEICS *.jpg *.jpeg *.png *.bmp"),
                ("All files", "*.*"),
            ]
        )
        if not file_path:
            return
        try:
            pil_img = load_image(Path(file_path))
        except Exception as exc:  # noqa: BLE001
            messagebox.showerror("Error", str(exc))
            return

        self.img_pil = pil_img
        self.img_cv = pil_to_cv(pil_img)
        self.place_image_on_canvas()
        self.init_handles()
        self.export_btn.config(state=tk.NORMAL)
        self.reset_btn.config(state=tk.NORMAL)
        self.status_var.set(f"Loaded {file_path}")

    def place_image_on_canvas(self) -> None:
        assert self.img_pil is not None
        canvas_w = int(self.canvas.winfo_width()) or 900
        canvas_h = int(self.canvas.winfo_height()) or 700
        img_w, img_h = self.img_pil.size
        scale = min(canvas_w / img_w, canvas_h / img_h, 1.0)
        self.scale = scale
        new_size = (int(img_w * scale), int(img_h * scale))
        resized = self.img_pil.resize(new_size, Image.LANCZOS)
        self.img_tk = ImageTk.PhotoImage(resized)
        self.canvas.delete("all")
        offset_x = (canvas_w - new_size[0]) // 2
        offset_y = (canvas_h - new_size[1]) // 2
        self.offset = (offset_x, offset_y)
        self.canvas.create_image(offset_x, offset_y, anchor="nw", image=self.img_tk)

    def init_handles(self) -> None:
        assert self.img_pil is not None
        w, h = self.img_pil.size
        margin = min(w, h) * 0.1
        self.handles = [
            (margin, margin),  # tl
            (w - margin, margin),  # tr
            (w - margin, h - margin),  # br
            (margin, h - margin),  # bl
        ]
        self.redraw_overlay()

    def image_to_canvas(self, pt):
        x, y = pt
        ox, oy = self.offset
        return (ox + x * self.scale, oy + y * self.scale)

    def canvas_to_image(self, pt):
        x, y = pt
        ox, oy = self.offset
        return ((x - ox) / self.scale, (y - oy) / self.scale)

    def redraw_overlay(self) -> None:
        for item in self.handle_items:
            self.canvas.delete(item)
        if self.line_item:
            self.canvas.delete(self.line_item)
        self.handle_items = []
        if not self.handles:
            return

        pts_canvas = [self.image_to_canvas(p) for p in self.handles]
        flat = [coord for pt in pts_canvas for coord in pt]
        self.line_item = self.canvas.create_polygon(
            flat, outline=LINE_COLOR, fill="", width=2
        )
        for x, y in pts_canvas:
            r = HANDLE_RADIUS
            item = self.canvas.create_oval(x - r, y - r, x + r, y + r, fill=HANDLE_COLOR, outline="")
            self.handle_items.append(item)

    def nearest_handle(self, pt_canvas, threshold=12):
        if not self.handles:
            return None
        min_idx = None
        min_dist = 1e9
        for idx, h in enumerate(self.handles):
            hx, hy = self.image_to_canvas(h)
            d = (hx - pt_canvas[0]) ** 2 + (hy - pt_canvas[1]) ** 2
            if d < min_dist:
                min_dist = d
                min_idx = idx
        if min_dist ** 0.5 <= threshold:
            return min_idx
        return None

    def on_click(self, event):
        self.dragging_idx = self.nearest_handle((event.x, event.y))

    def on_drag(self, event):
        if self.dragging_idx is None or self.img_pil is None:
            return
        x, y = self.canvas_to_image((event.x, event.y))
        w, h = self.img_pil.size
        x = min(max(0, x), w - 1)
        y = min(max(0, y), h - 1)
        self.handles[self.dragging_idx] = (x, y)
        self.redraw_overlay()

    def on_release(self, _event):
        self.dragging_idx = None

    def reset_handles(self):
        if self.img_pil is None:
            return
        self.init_handles()

    def export(self):
        if self.img_cv is None or len(self.handles) != 4:
            return
        # Order points: tl, tr, br, bl
        pts = np.array(self.handles, dtype="float32")
        # sort
        s = pts.sum(axis=1)
        diff = np.diff(pts, axis=1)
        ordered = np.zeros((4, 2), dtype="float32")
        ordered[0] = pts[np.argmin(s)]  # tl
        ordered[2] = pts[np.argmax(s)]  # br
        ordered[1] = pts[np.argmin(diff)]  # tr
        ordered[3] = pts[np.argmax(diff)]  # bl

        warped = compute_warp(ordered, self.img_cv)
        save_path = filedialog.asksaveasfilename(
            defaultextension=".jpg", filetypes=[("JPEG", "*.jpg"), ("All files", "*.*")]
        )
        if not save_path:
            return
        ok = cv2.imwrite(save_path, warped)
        if not ok:
            messagebox.showerror("Error", "Failed to save JPEG.")
        else:
            self.status_var.set(f"Saved: {save_path}")


def main():
    root = tk.Tk()
    app = DewarpApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
