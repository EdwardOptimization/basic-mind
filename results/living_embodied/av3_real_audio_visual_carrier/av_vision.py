"""
Real-time 2D Continuous Visual Retina + Movable Software Fovea Front-End.
Zero pretrained CNN, zero ImageNet labels, zero OCR — pure continuous spatial contrast,
oriented edge/Gabor filters, and peripheral salience gradient for motor-free active vision!
"""
import math
import numpy as np
import cv2

B_VIS = 8


class SoftwareFoveaRetina:
    """
    Takes any H x W x 3 BGR/RGB camera frame + current software fovea gaze (gx, gy) in [-1, 1]^2,
    returns:
      - vis[8]: 8 continuous foveal retina features (color contrast + 4 oriented edge filters + center-surround + radial symmetry)
      - periph[2]: (dx, dy) peripheral visual salience gradient pulling gaze toward moving/high-contrast objects!
    """
    def __init__(self, patch_size: int = 32):
        self.ps = patch_size
        self.prev_small = None
        # Precompute 4 oriented Gabor-like kernels (0, 45, 90, 135 deg) on 32x32 foveal patch
        yy, xx = np.mgrid[-1:1:complex(patch_size), -1:1:complex(patch_size)]
        r2 = xx * xx + yy * yy
        gauss = np.exp(-r2 / (2.0 * 0.42 * 0.42))
        self.filters = []
        for ang_deg in [0.0, 45.0, 90.0, 135.0]:
            th = math.radians(ang_deg)
            u = xx * math.cos(th) + yy * math.sin(th)
            k = gauss * np.cos(2.0 * math.pi * 1.8 * u)
            k -= k.mean()
            k /= (np.linalg.norm(k) + 1e-8)
            self.filters.append(k)
        # Center-surround DoG kernel
        dog = np.exp(-r2 / (2.0 * 0.22 * 0.22)) - 0.55 * np.exp(-r2 / (2.0 * 0.55 * 0.55))
        dog -= dog.mean()
        dog /= (np.linalg.norm(dog) + 1e-8)
        self.dog = dog
        # Radial ring kernel (distinguishes circles/hollow shapes vs solid blocks)
        ring = np.exp(-((np.sqrt(r2) - 0.52) ** 2) / (2.0 * 0.14 * 0.14)) - 0.5 * np.exp(-r2 / (2.0 * 0.20 * 0.20))
        ring -= ring.mean()
        ring /= (np.linalg.norm(ring) + 1e-8)
        self.ring = ring

    def reset(self):
        self.prev_small = None

    def process_frame(self, frame_rgb: np.ndarray, gaze_x: float, gaze_y: float) -> tuple:
        """
        frame_rgb: H x W x 3 uint8 or float32 [0..255]
        gaze_x, gaze_y in [-1, 1] (x right, y down)
        Returns (vis[8], periph[2], fovea_box_px)
        """
        img = frame_rgb.astype(np.float32)
        if img.max() > 1.5:
            img = img / 255.0
        H, W = img.shape[:2]

        # 1. Peripheral salience map (downsampled 32x32) combining contrast + temporal motion
        small = cv2.resize(img, (32, 32), interpolation=cv2.INTER_AREA)
        gray_s = 0.299 * small[:, :, 0] + 0.587 * small[:, :, 1] + 0.114 * small[:, :, 2]
        bg = float(np.median(gray_s))
        contrast = np.abs(gray_s - bg)
        if self.prev_small is not None:
            motion = np.abs(gray_s - self.prev_small)
            sal = contrast + 1.5 * motion
        else:
            sal = contrast
        self.prev_small = gray_s.copy()

        sal_sum = float(sal.sum())
        if sal_sum > 0.35:
            yy, xx = np.mgrid[-1:1:32j, -1:1:32j]
            cx = float((sal * xx).sum() / sal_sum)
            cy = float((sal * yy).sum() / sal_sum)
            periph = np.array([cx - gaze_x, cy - gaze_y], dtype=np.float64)
        else:
            periph = np.zeros(2, dtype=np.float64)

        # 2. Crop movable software fovea centered at (gaze_x, gaze_y), ~32% of min(H, W)
        half = max(12, int(0.18 * min(H, W)))
        px = int(round((gaze_x * 0.5 + 0.5) * (W - 1)))
        py = int(round((gaze_y * 0.5 + 0.5) * (H - 1)))
        x0, x1 = max(0, px - half), min(W, px + half)
        y0, y1 = max(0, py - half), min(H, py + half)
        crop = img[y0:y1, x0:x1]
        if crop.size == 0:
            return np.zeros(B_VIS, dtype=np.float64), periph, (x0, y0, x1, y1)
        patch = cv2.resize(crop, (self.ps, self.ps), interpolation=cv2.INTER_AREA)
        gray = 0.299 * patch[:, :, 0] + 0.587 * patch[:, :, 1] + 0.114 * patch[:, :, 2]
        # Opponent color channels (Red-Green, Blue-Yellow) + luminance contrast
        rg = float(np.mean(patch[:, :, 0] - patch[:, :, 1])) * 3.0
        by = float(np.mean(patch[:, :, 2] - 0.5 * (patch[:, :, 0] + patch[:, :, 1]))) * 3.0
        g_norm = gray - float(gray.mean())
        # 4 oriented Gabor responses + DoG + Ring
        feats = [
            rg,
            by,
            float(np.sum(g_norm * self.filters[0])) * 0.35,
            float(np.sum(g_norm * self.filters[1])) * 0.35,
            float(np.sum(g_norm * self.filters[2])) * 0.35,
            float(np.sum(g_norm * self.filters[3])) * 0.35,
            float(np.sum(g_norm * self.dog)) * 0.35,
            float(np.sum(g_norm * self.ring)) * 0.35,
        ]
        vis = np.tanh(np.array(feats, dtype=np.float64))
        return vis, periph, (x0, y0, x1, y1)


def render_object_frame(obj_type: str, ox: float, oy: float, size: int = 128, rng=None) -> np.ndarray:
    """Render a clean real-pixel 128x128 RGB camera frame with a colored shape/glyph at (ox, oy) in [-0.7, 0.7]^2."""
    frame = np.full((size, size, 3), 24, dtype=np.uint8)
    cx = int(round((ox * 0.5 + 0.5) * (size - 1)))
    cy = int(round((oy * 0.5 + 0.5) * (size - 1)))
    r = int(0.14 * size)
    if obj_type == "red_circle":
        cv2.circle(frame, (cx, cy), r, (235, 55, 55), -1)
    elif obj_type == "green_triangle":
        pts = np.array([[cx, cy - r], [cx - r, cy + r], [cx + r, cy + r]], np.int32)
        cv2.fillPoly(frame, [pts], (55, 225, 85))
    elif obj_type == "blue_square":
        cv2.rectangle(frame, (cx - r, cy - r), (cx + r, cy + r), (55, 120, 240), -1)
    elif obj_type == "yellow_hbar":
        cv2.rectangle(frame, (cx - int(1.3*r), cy - r//2), (cx + int(1.3*r), cy + r//2), (245, 220, 50), -1)
    elif obj_type == "cyan_vbar":
        cv2.rectangle(frame, (cx - r//2, cy - int(1.3*r)), (cx + r//2, cy + int(1.3*r)), (50, 230, 235), -1)
    elif obj_type == "magenta_ring":
        cv2.circle(frame, (cx, cy), r, (235, 60, 220), 5)
    elif obj_type == "white_cross":
        cv2.line(frame, (cx - r, cy - r), (cx + r, cy + r), (240, 240, 240), 5)
        cv2.line(frame, (cx - r, cy + r), (cx + r, cy - r), (240, 240, 240), 5)
    elif obj_type == "orange_glyph_A":
        cv2.putText(frame, "A", (cx - r, cy + r), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (250, 150, 40), 4, cv2.LINE_AA)
    elif obj_type == "purple_glyph_B":
        cv2.putText(frame, "B", (cx - r, cy + r), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (185, 80, 245), 4, cv2.LINE_AA)
    elif "_" in obj_type:
        # General compositional real-pixel Color x Shape generator (e.g. red_square, blue_circle, green_ring)
        color_map = {
            "red": (235, 55, 55), "green": (55, 225, 85),
            "blue": (55, 120, 240), "yellow": (245, 220, 50),
        }
        cname, sname = obj_type.split("_", 1)
        col = color_map.get(cname, (220, 220, 220))
        if sname == "circle":
            cv2.circle(frame, (cx, cy), r, col, -1)
        elif sname == "square":
            cv2.rectangle(frame, (cx - r, cy - r), (cx + r, cy + r), col, -1)
        elif sname == "triangle":
            pts = np.array([[cx, cy - r], [cx - r, cy + r], [cx + r, cy + r]], np.int32)
            cv2.fillPoly(frame, [pts], col)
        elif sname == "hbar":
            cv2.rectangle(frame, (cx - int(1.3*r), cy - r//2), (cx + int(1.3*r), cy + r//2), col, -1)
        elif sname == "vbar":
            cv2.rectangle(frame, (cx - r//2, cy - int(1.3*r)), (cx + r//2, cy + int(1.3*r)), col, -1)
        elif sname == "ring":
            cv2.circle(frame, (cx, cy), r, col, 5)
    if rng is not None:
        noise = rng.normal(0.0, 5.0, size=frame.shape)
        frame = np.clip(frame.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    return frame
