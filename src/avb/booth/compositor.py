"""Compositor: generated frame + person mask + theme assets -> output frame (SPEC 4.9, T-41).

Inputs are at generation resolution and in generation (crop) coordinates: the generated
image and ``Conditioned.mask`` from the same request. The output is the virtual camera
view (the smoothed crop) at output resolution.

Per frame, at generation resolution (cheap):
1. mirror the camera-derived layers (generated image, mask) if enabled;
2. grade the person layer toward the theme tint;
3. ``person_on_plate``: feather the mask into an alpha ramp exactly ``feather_px`` output
   pixels wide (signed distance to the 0.5 contour), add rim light along that ramp;
then at output resolution:
4. upscale (injectable; T-43 provides the tuned upscaler) and blend over the background
   plate (``person_on_plate``) or use the generated frame as is (``full_frame``);
5. alpha-blend the RGBA overlay on top.

Mirroring happens exactly once, here: vision, conditioning and generation all run on the
unmirrored camera image (so left/right landmarks and gestures stay correct), and the
designed assets (background, overlay) are never flipped, so their text reads correctly.
Only the camera-derived layer is flipped, which is the same as flipping the finished
frame of a symmetric theme.
"""

from __future__ import annotations

from collections.abc import Callable

import cv2
import numpy as np

from avb.booth.theme import Theme
from avb.booth.upscale import upscale_roi
from avb.gen.passthrough import grade

Upscaler = Callable[[np.ndarray, int, int], np.ndarray]


def _erode_mask(mask: np.ndarray, px: int = 2) -> np.ndarray:
    """Pull the cut inward so the generated outline does not leave a bright rim."""
    if px <= 0 or float(mask.max()) == 0.0:
        return mask
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (px * 2 + 1, px * 2 + 1))
    return cv2.erode(mask, k)


def _match_light(gen: np.ndarray, camera: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Move the generated body's average color a step toward the camera light.

    The jersey stays the generated color; only the lighting bias follows the room.
    """
    m = mask > 0.5
    if int(m.sum()) < 32 or camera.shape[:2] != gen.shape[:2]:
        return gen
    delta = camera[m].astype(np.float32).mean(axis=0) - gen[m].astype(np.float32).mean(axis=0)
    out = gen.astype(np.float32)
    out[m] += 0.15 * delta
    return np.clip(out, 0, 255).astype(np.uint8)


def _prepare_person(
    gen: np.ndarray,
    mask: np.ndarray,
    camera: np.ndarray | None,
    keep: np.ndarray | None,
    comp: Compositor,
) -> tuple[np.ndarray, np.ndarray]:
    """Face and hair stay the camera. A still jersey blends a little with the previous one."""
    # person_on_plate keeps the mask edge where the theme's feather is measured.
    # The inward pull is for the live camera cut, where a generated outline leaves a rim.
    if comp.theme is not None and comp.theme.mode == "person_on_camera":
        mask = _erode_mask(mask)
    if keep is not None:
        if keep.shape[:2] != mask.shape[:2]:
            keep = cv2.resize(keep, (mask.shape[1], mask.shape[0]), interpolation=cv2.INTER_LINEAR)
        # same unmirrored coordinates as gen and mask; person_layer flips them together
        mask = mask * (1.0 - np.clip(keep, 0.0, 1.0))
    if camera is not None and comp.theme is not None and comp.theme.mode == "person_on_camera":
        gen = _match_light(gen, camera, mask)
        if (
            comp._jersey_prev is not None
            and comp._cam_prev is not None
            and comp._jersey_prev.shape == gen.shape
            and comp._cam_prev.shape == camera.shape
        ):
            mot = float(np.abs(camera.astype(np.int16) - comp._cam_prev.astype(np.int16)).mean())
            if mot < 6.0:
                body = mask > 0.4
                mixed = gen.astype(np.float32) * 0.65 + comp._jersey_prev.astype(np.float32) * 0.35
                gen = gen.copy()
                gen[body] = np.clip(mixed, 0, 255).astype(np.uint8)[body]
        comp._cam_prev = camera
        comp._jersey_prev = gen
    return gen, mask


def default_upscale(img: np.ndarray, w: int, h: int) -> np.ndarray:
    if img.shape[1] == w and img.shape[0] == h:
        return img
    return cv2.resize(img, (w, h), interpolation=cv2.INTER_CUBIC)


def cover_resize(img: np.ndarray, w: int, h: int) -> np.ndarray:
    """Scale to fill (w, h) and center-crop the overflow (no letterbox, no distortion)."""
    ih, iw = img.shape[:2]
    s = max(w / iw, h / ih)
    nw, nh = max(w, round(iw * s)), max(h, round(ih * s))
    interp = cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC
    r = cv2.resize(img, (nw, nh), interpolation=interp) if (nw, nh) != (iw, ih) else img
    x0, y0 = (nw - w) // 2, (nh - h) // 2
    return np.ascontiguousarray(r[y0 : y0 + h, x0 : x0 + w])


def feather_alpha(mask: np.ndarray, width: float) -> np.ndarray:
    """Alpha ramp across the mask's 0.5 contour, ``width`` pixels wide (0 = hard edge).

    Uses the signed distance to the contour, so the transition is the same width
    everywhere regardless of how soft the input mask already is. Work is limited to the
    mask's bounding box plus the ramp margin.
    """
    inside = (mask >= 0.5).astype(np.uint8)
    if width <= 0:
        return inside.astype(np.float32)
    box = bbox(inside)
    if box is None:
        return np.zeros(mask.shape, np.float32)
    if inside.all():
        return np.ones(mask.shape, np.float32)
    h, w = mask.shape
    m = int(np.ceil(width / 2)) + 2
    x0, y0 = max(0, box[0] - m), max(0, box[1] - m)
    x1, y1 = min(w, box[2] + m), min(h, box[3] + m)
    sub = inside[y0:y1, x0:x1]
    d_in = cv2.distanceTransform(sub, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    if sub.all():  # region fully inside (mask touches the frame on all sides)
        d_out = np.zeros_like(d_in)
    else:
        d_out = cv2.distanceTransform(1 - sub, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    # pixel centers: the contour lies half a pixel outside the last inside pixel
    signed = np.where(sub > 0, d_in - 0.5, 0.5 - d_out)
    out = np.zeros(mask.shape, np.float32)
    out[y0:y1, x0:x1] = np.clip(signed / width + 0.5, 0.0, 1.0)
    return out


def blend_over(base: np.ndarray, top: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    """``alpha * top + (1 - alpha) * base``; exact ``base`` where alpha == 0."""
    a = alpha.astype(np.float32)
    return cv2.blendLinear(top, base, a, 1.0 - a)


def row_spans(alpha: np.ndarray, pad: int = 0) -> list[tuple[int, int]]:
    """Row ranges [y0, y1) that contain any alpha > 0 (blend work is limited to these)."""
    rows = np.flatnonzero(alpha.max(axis=1) > 0)
    if rows.size == 0:
        return []
    breaks = np.flatnonzero(np.diff(rows) > 1)
    starts = np.r_[rows[0], rows[breaks + 1]]
    ends = np.r_[rows[breaks], rows[-1]] + 1
    h = alpha.shape[0]
    return [(max(0, int(a) - pad), min(h, int(b) + pad)) for a, b in zip(starts, ends, strict=True)]


def bbox(alpha: np.ndarray) -> tuple[int, int, int, int] | None:
    """(x0, y0, x1, y1) of alpha > 0, or None."""
    ys = np.flatnonzero(alpha.max(axis=1) > 0)
    if ys.size == 0:
        return None
    xs = np.flatnonzero(alpha.max(axis=0) > 0)
    return int(xs[0]), int(ys[0]), int(xs[-1]) + 1, int(ys[-1]) + 1


class Compositor:
    def __init__(
        self,
        out_width: int = 1080,
        out_height: int = 1920,
        mirror: bool = True,
        upscale: Upscaler | None = None,
    ) -> None:
        self.out_w, self.out_h = out_width, out_height
        self.mirror = mirror
        self.upscale = upscale or default_upscale
        self.theme: Theme | None = None
        self._plate: np.ndarray | None = None
        self._overlay_rgb: np.ndarray | None = None
        self._overlay_a: np.ndarray | None = None
        self._overlay_rows: list[tuple[int, int]] = []
        self._empty: np.ndarray | None = None
        # person_on_camera: the flipped, resized background of the last camera image it
        # was made from (the empty-scene plate stays the same object for many frames)
        self._bg_src: np.ndarray | None = None
        self._bg: np.ndarray | None = None
        self._jersey_prev: np.ndarray | None = None
        self._cam_prev: np.ndarray | None = None

    def set_theme(self, theme: Theme) -> None:
        """Cache the theme's assets at output resolution (once per theme switch)."""
        w, h = self.out_w, self.out_h
        self.theme = theme
        background, overlay = theme.background, theme.overlay
        if w > h:  # landscape screen: a portrait frame cover-cropped would lose its edges
            if theme.background_landscape is not None:
                background = theme.background_landscape
            if theme.overlay_landscape is not None:
                overlay = theme.overlay_landscape
        self._plate = cover_resize(background, w, h) if background is not None else None
        if theme.mode == "person_on_plate" and self._plate is None:
            raise ValueError(f"theme {theme.id!r}: person_on_plate needs a background")
        if overlay is not None:
            ov = cover_resize(overlay, w, h)
            self._overlay_rgb = np.ascontiguousarray(ov[..., :3])
            self._overlay_a = ov[..., 3].astype(np.float32) / 255.0
            self._overlay_rows = row_spans(self._overlay_a)
        else:
            self._overlay_rgb = self._overlay_a = None
            self._overlay_rows = []
        self._empty = None
        self._jersey_prev = self._cam_prev = None

    def compose_empty(self) -> np.ndarray:
        """The theme without anyone in it (idle screen): plate (or black) + overlay.
        Cached; callers must not modify the returned array."""
        if self._empty is None:
            base = (
                self._plate
                if self._plate is not None
                else np.zeros((self.out_h, self.out_w, 3), np.uint8)
            )
            out = base.copy()
            if self._overlay_rgb is not None:
                for y0, y1 in self._overlay_rows:
                    out[y0:y1] = blend_over(
                        out[y0:y1],
                        self._overlay_rgb[y0:y1],
                        self._overlay_a[y0:y1],  # type: ignore[index]
                    )
            out.setflags(write=False)
            self._empty = out
        return self._empty

    def _full_gen_frame(self) -> bool:
        """Show the whole generated image (full_frame). person_on_plate uses the camera cutout."""
        theme = self.theme
        assert theme is not None
        return theme.mode == "full_frame"

    def person_layer(self, gen: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(graded person image, alpha) at generation resolution, mirrored if enabled."""
        theme = self.theme
        assert theme is not None, "call set_theme() first"
        if gen.shape[:2] != mask.shape[:2]:
            raise ValueError(f"image {gen.shape[:2]} and mask {mask.shape[:2]} sizes differ")
        if self.mirror:
            gen, mask = cv2.flip(gen, 1), cv2.flip(mask, 1)
        if self._full_gen_frame():
            img = grade(gen, theme.look.tint, theme.look.tint_strength)
            return img, np.ones(mask.shape, np.float32)
        scale = gen.shape[1] / self.out_w  # feather_px is in output pixels
        alpha = feather_alpha(mask, theme.look.feather_px * scale)
        box = bbox(alpha)
        img = gen.copy()
        if box is None:
            return img, alpha
        x0, y0, x1, y1 = box  # only the people's pixels are visible: grade just those
        roi = grade(gen[y0:y1, x0:x1], theme.look.tint, theme.look.tint_strength)
        if theme.look.rim_light > 0:
            a = alpha[y0:y1, x0:x1]
            band = np.clip(4.0 * a * (1.0 - a), 0.0, 1.0) * (theme.look.rim_light * 0.5)
            roif = roi.astype(np.float32)
            roif += band[..., None] * (255.0 - roif)
            roi = roif.astype(np.uint8)
        img[y0:y1, x0:x1] = roi
        return img, alpha

    def compose(
        self,
        gen: np.ndarray,
        mask: np.ndarray,
        camera: np.ndarray | None = None,
        keep: np.ndarray | None = None,
    ) -> np.ndarray:
        """(out_h, out_w, 3) uint8 RGB output frame.

        ``camera``: the camera crop the generation came from (generation resolution);
        the background of ``person_on_camera`` themes. ``keep``: face and hair (1 = show
        the camera there, so the generator only supplies the body)."""
        if not self._full_gen_frame():
            gen, mask = _prepare_person(gen, mask, camera, keep, self)
        img, alpha = self.person_layer(gen, mask)
        w, h = self.out_w, self.out_h
        assert self.theme is not None
        if self._full_gen_frame():
            out = self.upscale(img, w, h)
            if out is img:
                out = out.copy()
        else:
            if self.theme.mode == "person_on_camera":
                if camera is None:
                    raise ValueError("person_on_camera needs the camera image")
                out = self._camera_background(camera).copy()
            else:
                out = self._plate.copy()  # type: ignore[union-attr]
            box = bbox(alpha)
            if box is not None:
                # work only on the people's bounding box (output pixels), 1 px margin
                sx, sy = w / alpha.shape[1], h / alpha.shape[0]
                x0, y0 = max(0, int(box[0] * sx) - 1), max(0, int(box[1] * sy) - 1)
                x1, y1 = (
                    min(w, int(np.ceil(box[2] * sx)) + 1),
                    min(h, int(np.ceil(box[3] * sy)) + 1),
                )
                roi = getattr(self.upscale, "roi", None)
                person = roi(img, w, h, (x0, y0, x1, y1)) if callable(roi) else None
                if person is None:
                    person = self.upscale(img, w, h)[y0:y1, x0:x1]
                a = upscale_roi(alpha, w, h, (x0, y0, x1, y1), cv2.INTER_LINEAR)
                out[y0:y1, x0:x1] = blend_over(out[y0:y1, x0:x1], person, a)
        if self._overlay_rgb is not None:
            for y0, y1 in self._overlay_rows:
                out[y0:y1] = blend_over(
                    out[y0:y1],
                    self._overlay_rgb[y0:y1],
                    self._overlay_a[y0:y1],  # type: ignore[index]
                )
        return out

    def _camera_background(self, camera: np.ndarray) -> np.ndarray:
        """Mirrored camera at output size. A plain resize: sharpening is for generated
        images and only amplifies sensor noise here (T-90). Cached per source image."""
        if camera is not self._bg_src or self._bg is None:
            cam = cv2.flip(camera, 1) if self.mirror else camera
            w, h = self.out_w, self.out_h
            interp = cv2.INTER_AREA if w < cam.shape[1] else cv2.INTER_CUBIC
            self._bg = cv2.resize(cam, (w, h), interpolation=interp)
            self._bg_src = camera
        return self._bg
