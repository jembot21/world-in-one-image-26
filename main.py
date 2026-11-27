#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Render one 1024x1024 broadsheet page summing up world news for 26 Nov 2026.

Content lives in stories.json (repo root). The page is drawn with Pillow and
the bundled Liberation Sans fonts, at 3x supersampling, then downscaled once
with LANCZOS. Output is deterministic: no time, no randomness, sorted JSON
keys are not used but every draw order is fixed by the data file order.

If Pillow is not importable the program bootstraps it from a vendored wheel
matching the running CPython (3.12/3.13, manylinux x86_64), extracted into a
cache directory under the OS temporary directory. The repo tree and the output
directory are never written to.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import sys
import tempfile
import zipfile
from dataclasses import dataclass, field
from typing import Callable, Iterable, Sequence


# --------------------------------------------------------------------------
# Paths and constants
# --------------------------------------------------------------------------

HERE = os.path.dirname(os.path.abspath(__file__))
FONT_DIR = os.path.join(HERE, "fonts")
VENDOR_DIR = os.path.join(HERE, "vendor")
STORIES_PATH = os.path.join(HERE, "stories.json")


def _word_count(text: str) -> int:
    """Count visible words: a token counts only if it carries a letter or digit.

    That keeps real copy (dates like 26/11, figures like 3.25%, hyphenates) and
    drops pure separators such as the middot and the em dash.
    """
    return sum(1 for tok in text.split() if any(ch.isalnum() for ch in tok))

PAGE = 1024           # final page size in pixels
SS = 3                # supersampling factor
W = PAGE * SS         # working canvas size

FONT_REGULAR = os.path.join(FONT_DIR, "LiberationSans-Regular.ttf")
FONT_BOLD = os.path.join(FONT_DIR, "LiberationSans-Bold.ttf")
FONT_ITALIC = os.path.join(FONT_DIR, "LiberationSans-Italic.ttf")

# --------------------------------------------------------------------------
# Palette. A classic broadsheet: warm off-white paper, near-black warm-grey
# body ink, one deep red rule under the nameplate, a faded steel blue for the
# weather lead, and a single dark-ochre tint for section heads and the day's
# figures. Every accent is desaturated; nothing on the page is bright.
# --------------------------------------------------------------------------

PAPER = (247, 244, 236)          # warm off-white stock
INK = (34, 32, 30)               # near-black warm grey body ink
DEEP_RED = (129, 33, 30)         # nameplate rule
STEEL = (86, 112, 136)           # faded steel blue for the storm scene
STEEL_WASH = (233, 238, 243)     # faintest blue-grey wash behind it
OCHRE = (150, 108, 54)           # faint warm sepia tint for heads and figures


def _as_rgb(colour) -> tuple[int, int, int]:
    """Normalise a colour argument (int grey, 3-tuple, or None) to RGB."""
    if colour is None:
        return INK
    if isinstance(colour, tuple):
        return colour
    return (colour, colour, colour)


# --------------------------------------------------------------------------
# Pillow bootstrap (offline, from vendored wheels)
# --------------------------------------------------------------------------

def _pillow_cache_root() -> str:
    """A directory under the OS temporary directory, never in the repo."""
    return os.path.join(tempfile.gettempdir(), "wi1i-pillow-12.0.0")


def _wheel_for_running_python() -> str:
    tag = "cp%d%d" % sys.version_info[:2]
    names = sorted(
        os.listdir(VENDOR_DIR)
    )
    matches = [
        n for n in names
        if n.startswith("pillow-12.0.0-") and ("-%s-" % tag) in n and n.endswith(".whl")
    ]
    if not matches:
        raise SystemExit(
            "Pillow is not installed and no vendored wheel matches CPython %s in %s"
            % (tag, VENDOR_DIR)
        )
    return os.path.join(VENDOR_DIR, matches[0])


def ensure_pillow() -> None:
    """Import PIL, bootstrapping it from a vendored wheel if needed."""
    try:
        import PIL  # noqa: F401
        return
    except ImportError:
        pass

    wheel = _wheel_for_running_python()
    with open(wheel, "rb") as fh:
        digest = hashlib.sha256(fh.read()).hexdigest()
    dest = os.path.join(_pillow_cache_root(), digest[:16])
    marker = os.path.join(dest, ".complete")

    if not os.path.exists(marker):
        tmp = dest + ".tmp-%d" % os.getpid()
        shutil.rmtree(tmp, ignore_errors=True)
        os.makedirs(tmp, exist_ok=True)
        with zipfile.ZipFile(wheel) as zf:
            for info in zf.infolist():
                name = info.filename
                if name.endswith("/"):
                    continue
                if not (name.startswith("PIL/") or name.startswith("pillow.libs/")):
                    continue
                out = os.path.join(tmp, name)
                os.makedirs(os.path.dirname(out), exist_ok=True)
                with zf.open(info) as src, open(out, "wb") as dst:
                    shutil.copyfileobj(src, dst)
        with open(os.path.join(tmp, ".version"), "w", encoding="utf-8") as fh:
            fh.write("pillow-12.0.0\n")
        # Publish atomically so concurrent runs never see a half-extracted tree.
        try:
            os.rename(tmp, dest)
        except OSError:
            shutil.rmtree(tmp, ignore_errors=True)
        with open(marker, "w", encoding="utf-8") as fh:
            fh.write("ok\n")

    sys.path.insert(0, dest)
    try:
        import PIL  # noqa: F401
    except ImportError as exc:  # pragma: no cover - only on a broken wheel
        raise SystemExit("failed to bootstrap Pillow from %s: %s" % (wheel, exc))


ensure_pillow()

from PIL import Image, ImageDraw, ImageFont  # noqa: E402


# --------------------------------------------------------------------------
# Layout primitives. Every block of ink is registered so the page can prove
# that nothing overlaps, escapes its cell or runs past the bottom margin.
# --------------------------------------------------------------------------


class LayoutError(RuntimeError):
    """Raised when copy would not fit, overlap or clip."""


@dataclass(frozen=True)
class Rect:
    x: float
    y: float
    w: float
    h: float
    name: str = ""

    @property
    def x1(self) -> float:
        return self.x + self.w

    @property
    def y1(self) -> float:
        return self.y + self.h

    def overlaps(self, other: "Rect") -> bool:
        pad = 0.5  # working pixels; allows shared rules but not real overlap
        return (
            self.x + pad < other.x1
            and other.x + pad < self.x1
            and self.y + pad < other.y1
            and other.y + pad < self.y1
        )

    def __str__(self) -> str:
        return "%s[%.1f,%.1f %.1fx%.1f]" % (self.name or "rect", self.x, self.y, self.w, self.h)


def _pt(size_final: float) -> int:
    """Convert a final-page pixel size into the supersampled working size."""
    return max(1, int(round(size_final * SS)))


class Page:
    """A supersampled white canvas with checked text placement.

    Every public method takes coordinates and type sizes in *final page*
    pixels; the canvas is SS times larger and all drawing is scaled up. That
    keeps the layout code readable and lets the render shrink once at the end.
    """

    def __init__(self, size: int = W) -> None:
        self.size = size
        self.k = size / float(PAGE)
        self.img = Image.new("RGB", (size, size), PAPER)
        self.draw = ImageDraw.Draw(self.img)
        self._fonts: dict[tuple[str, int], ImageFont.FreeTypeFont] = {}
        self.blocks: list[Rect] = []
        self.rules: list[Rect] = []
        self.lines: list[Rect] = []
        self.words = 0  # every word actually drawn as text on the page

    # -- fonts ---------------------------------------------------------
    def font(self, kind: str, size_final: float) -> ImageFont.FreeTypeFont:
        path = {"regular": FONT_REGULAR, "bold": FONT_BOLD, "italic": FONT_ITALIC}[kind]
        px = _pt(size_final)
        key = (kind, px)
        if key not in self._fonts:
            self._fonts[key] = ImageFont.truetype(path, px)
        return self._fonts[key]

    def measure(self, text: str, font: ImageFont.FreeTypeFont) -> float:
        """Width of text in final-page pixels."""
        return self.draw.textlength(text, font=font) / self.k

    def ascent(self, font: ImageFont.FreeTypeFont) -> float:
        return font.getmetrics()[0] / self.k

    # -- ink -----------------------------------------------------------
    def register(self, rect: Rect, check_overlap: bool = True) -> Rect:
        if check_overlap:
            for other in self.blocks:
                if rect.overlaps(other):
                    raise LayoutError(
                        "overlap: %s and %s (text would collide)" % (rect, other)
                    )
        self.blocks.append(rect)
        return rect

    def rule(
        self,
        x: float,
        y: float,
        w: float,
        weight_final: float = 0.8,
        colour=None,
    ) -> None:
        if w <= 0:
            raise LayoutError("zero-width rule")
        t = max(1, int(round(weight_final * self.k)))
        x0 = int(round(x * self.k))
        yy = int(round(y * self.k))
        x1 = int(round((x + w) * self.k))
        self.draw.rectangle([x0, yy, x1 - 1, yy + t - 1], fill=_as_rgb(colour))
        self.rules.append(Rect(x, y, w, weight_final, "rule"))

    def vrule(
        self,
        x: float,
        y: float,
        h: float,
        weight_final: float = 0.8,
        colour=None,
    ) -> None:
        """A vertical rule of a real line weight, h final pixels tall."""
        if h <= 0:
            raise LayoutError("zero-height rule")
        t = max(1, int(round(weight_final * self.k)))
        xx = int(round(x * self.k))
        y0 = int(round(y * self.k))
        y1 = int(round((y + h) * self.k))
        self.draw.rectangle([xx, y0, xx + t - 1, y1 - 1], fill=_as_rgb(colour))
        self.rules.append(Rect(x, y, weight_final, h, "vrule"))

    # -- text ----------------------------------------------------------
    def wrap(self, text: str, font: ImageFont.FreeTypeFont, width: float) -> list[str]:
        words = text.split()
        out: list[str] = []
        cur = ""
        for word in words:
            trial = word if not cur else cur + " " + word
            if self.measure(trial, font) <= width:
                cur = trial
            else:
                if not cur:
                    raise LayoutError("word wider than its column: %r" % word)
                out.append(cur)
                cur = word
                if self.measure(cur, font) > width:
                    raise LayoutError("word wider than its column: %r" % word)
        if cur:
            out.append(cur)
        return out

    def para(
        self,
        x: float,
        y: float,
        width: float,
        text: str,
        font: ImageFont.FreeTypeFont,
        line_height: float,
        max_h: float,
        *,
        name: str = "text",
        tracking: float = 0.0,
        align: str = "left",
        colour=None,
    ) -> Rect:
        """Draw a wrapped paragraph inside a width x max_h cell, or raise."""
        ink = _as_rgb(colour)
        self.words += _word_count(text)
        lines = self.wrap(text, font, width)
        need = len(lines) * line_height
        if need > max_h + 0.01:
            raise LayoutError(
                "%s: %d lines need %.1f final px but only %.1f available "
                "(%.1f px per line, %.1f wide) :: %r"
                % (name, len(lines), need, max_h, line_height, width, text[:70])
            )
        for i, line in enumerate(lines):
            ly = y + i * line_height
            lx = x
            if align != "left":
                slack = width - self.measure(line, font)
                if align == "center":
                    lx = x + slack / 2.0
                elif align == "right":
                    lx = x + slack
                elif align == "justify" and i < len(lines) - 1 and len(line.split()) > 1:
                    self._justified_line(lx, ly, width, line, font, ink)
                    continue
            if tracking:
                self._tracked_line(lx, ly, line, font, tracking, ink)
            else:
                self.draw.text((lx * self.k, ly * self.k), line, font=font, fill=ink)
            self.lines.append(Rect(lx, ly, self.measure(line, font), line_height, name))
        return self.register(Rect(x, y, width, need, name))

    def _tracked_line(self, x: float, y: float, line: str, font, tracking: float, ink=INK) -> None:
        cx = x
        for idx, ch in enumerate(line):
            self.draw.text((cx * self.k, y * self.k), ch, font=font, fill=ink)
            cx += self.measure(ch, font) + (tracking if idx < len(line) - 1 else 0)

    def _justified_line(self, x: float, y: float, width: float, line: str, font, ink=INK) -> None:
        words = line.split()
        natural = self.measure(line, font)
        gap = (width - natural) / max(1, len(words) - 1) + self.measure(" ", font)
        cx = x
        for word in words:
            self.draw.text((cx * self.k, y * self.k), word, font=font, fill=ink)
            cx += self.measure(word, font) + gap

    def label(
        self,
        x: float,
        y: float,
        text: str,
        font,
        max_w: float,
        *,
        name: str = "label",
        tracking: float = 0.0,
        line_h: float | None = None,
        colour=None,
    ) -> Rect:
        """A single unwrapped line that must fit its width."""
        ink = _as_rgb(colour)
        self.words += _word_count(text)
        w = self.measure(text, font) + tracking * max(0, len(text) - 1)
        if w > max_w + 0.01:
            raise LayoutError(
                "%s: line is %.1f wide, cell is %.1f :: %r" % (name, w, max_w, text)
            )
        if tracking:
            self._tracked_line(x, y, text, font, tracking, ink)
        else:
            self.draw.text((x * self.k, y * self.k), text, font=font, fill=ink)
        h = line_h if line_h is not None else font.size / self.k
        return self.register(Rect(x, y, w, h, name))

    def assert_inside(self, rect: Rect, left: float, top: float, right: float, bottom: float) -> None:
        if rect.x < left - 0.01 or rect.y < top - 0.01 or rect.x1 > right + 0.01 or rect.y1 > bottom + 0.01:
            raise LayoutError("%s escapes its frame" % rect)


# --------------------------------------------------------------------------
# Illustrations. Ten small black-ink drawings, shapes and lines only.
# Each is given a box in working pixels and maps a 0..1 grid onto it, so the
# same code draws the 120x50 illustration at any supersampling factor.
# --------------------------------------------------------------------------


class Ink:
    """A tiny drawing surface clamped to an illustration box."""

    def __init__(self, page: Page, box: Rect, colour=None, wash=None) -> None:
        self.page = page
        self.rect = box
        self.x = box.x
        self.y = box.y
        self.w = box.w
        self.h = box.h
        k = page.k
        self.colour = _as_rgb(colour)
        self.wash = wash
        self.unit = max(1.0, box.w / 120.0)  # stroke scale: 1 working px at 1x art
        # Draw on a private tile so nothing can bleed past the illustration
        # frame; the tile is pasted back only inside the registered box.
        self.img = Image.new("L", (int(round(box.w * k)), int(round(box.h * k))), 255)
        self.d = ImageDraw.Draw(self.img)
        self.x = 0.0
        self.y = 0.0

    def paste(self) -> None:
        k = self.page.k
        # Map the L mask onto the page: 0 becomes the chosen ink colour, 255
        # becomes the paper (or an optional faint wash behind the drawing).
        bg = PAPER if self.wash is None else self.wash
        tile = Image.new("RGB", self.img.size, bg)
        mask = self.img.point(lambda v: 255 - v)  # shapes opaque, paper clear
        solid = Image.new("RGB", self.img.size, self.colour)
        tile.paste(solid, (0, 0), mask)
        self.page.img.paste(tile, (int(round(self.rect.x * k)), int(round(self.rect.y * k))))

    def p(self, u: float, v: float) -> tuple[float, float]:
        k = self.page.k
        return (self.x + u * self.w) * k, (self.y + v * self.h) * k

    def line(self, u1: float, v1: float, u2: float, v2: float, weight: float = 1.6) -> None:
        a = self.p(u1, v1)
        b = self.p(u2, v2)
        self.d.line([a, b], fill=0, width=max(1, int(round(weight * self.unit))))

    def poly(self, pts: Sequence[tuple[float, float]], weight: float = 1.4, fill=None) -> None:
        xy = [self.p(u, v) for u, v in pts]
        if fill is not None:
            self.d.polygon(xy, fill=fill, outline=0)
        else:
            self.d.line(xy + [xy[0]], fill=0, width=max(1, int(round(weight * self.unit))))

    def box(self, u0: float, v0: float, u1: float, v1: float, weight: float = 1.2, fill=None) -> None:
        x0, y0 = self.p(u0, v0)
        x1, y1 = self.p(u1, v1)
        self.d.rectangle(
            [x0, y0, x1, y1],
            outline=0,
            fill=fill,
            width=max(1, int(round(weight * self.unit))),
        )

    def disc(self, u: float, v: float, r: float, weight: float = 1.2, fill=None) -> None:
        cx, cy = self.p(u, v)
        rr = r * self.w
        self.d.ellipse(
            [cx - rr, cy - rr, cx + rr, cy + rr],
            outline=0,
            fill=fill,
            width=max(1, int(round(weight * self.unit))),
        )

    def arc(self, u0: float, v0: float, u1: float, v1: float, start: float, end: float, weight: float = 1.4) -> None:
        x0, y0 = self.p(u0, v0)
        x1, y1 = self.p(u1, v1)
        self.d.arc([x0, y0, x1, y1], start=start, end=end, fill=0, width=max(1, int(round(weight * self.unit))))


def scene_storm(ink: Ink) -> None:
    # Spiral bands of a nor'easter over a coastline.
    ink.arc(0.02, -0.55, 0.72, 0.95, 120, 400, 2.8)
    ink.arc(0.06, -0.46, 0.68, 0.87, 133, 414, 2.2)
    ink.arc(0.10, -0.35, 0.64, 0.80, 150, 430, 2.6)
    ink.arc(0.14, -0.27, 0.60, 0.72, 165, 448, 2.0)
    ink.arc(0.18, -0.18, 0.56, 0.64, 180, 470, 2.4)
    ink.arc(0.22, -0.09, 0.52, 0.56, 200, 492, 1.8)
    ink.arc(0.26, 0.00, 0.48, 0.48, 225, 520, 1.5)
    # A hooked band curling into the circulation.
    ink.line(0.30, 0.12, 0.36, 0.30, 2.0)
    ink.line(0.33, 0.20, 0.40, 0.30, 1.4)
    # Driving rain, hatched across the western quadrant.
    for i in range(9):
        u = 0.04 + i * 0.058
        ink.line(u, 0.42, u - 0.045, 0.60, 1.8)
    for i in range(7):
        u = 0.08 + i * 0.055
        ink.line(u, 0.28, u - 0.040, 0.42, 1.3)
    # Coastline, over a solid steel landmass that anchors the scene.
    coast = [(0.0, 0.70), (0.14, 0.68), (0.26, 0.74), (0.40, 0.72),
             (0.52, 0.80), (0.70, 0.78), (0.84, 0.86), (1.0, 0.84)]
    ink.poly(coast + [(1.0, 1.0), (0.0, 1.0)], 0, fill=0)
    ink.poly(coast, 2.4)
    # A parade balloon sagging under the wind.
    ink.disc(0.80, 0.32, 0.095, 2.2, fill=0)
    ink.line(0.86, 0.39, 0.92, 0.58, 1.6)
    ink.line(0.90, 0.38, 0.95, 0.54, 1.6)
    ink.line(0.76, 0.41, 0.70, 0.56, 1.6)
    ink.line(0.70, 0.56, 0.66, 0.60, 1.3)


def scene_drones(ink: Ink) -> None:
    # Rooftops, a swarm of quadcopters and missile arcs.
    ink.box(0.02, 0.64, 0.22, 1.0, 1.2)
    ink.box(0.24, 0.52, 0.42, 1.0, 1.2)
    ink.box(0.44, 0.70, 0.60, 1.0, 1.2)
    ink.box(0.62, 0.58, 0.80, 1.0, 1.2)
    ink.box(0.82, 0.66, 1.0, 1.0, 1.2)
    ink.poly([(0.24, 0.52), (0.33, 0.40), (0.42, 0.52)], 1.2)
    ink.poly([(0.62, 0.58), (0.71, 0.46), (0.80, 0.58)], 1.2)
    for i in range(4):
        ink.box(0.09 + i * 0.07, 0.74, 0.12 + i * 0.07, 0.80, 0.8)
    for i in range(3):
        ink.box(0.29 + i * 0.05, 0.62, 0.32 + i * 0.05, 0.68, 0.8)
        ink.box(0.68 + i * 0.04, 0.68, 0.71 + i * 0.04, 0.74, 0.8)
    drones = [(0.14, 0.22), (0.30, 0.12), (0.46, 0.24), (0.60, 0.10), (0.76, 0.20), (0.88, 0.08), (0.36, 0.34), (0.68, 0.34)]
    for i, (u, v) in enumerate(drones):
        r = 0.030
        ink.line(u - r, v, u + r, v, 1.0)
        ink.line(u, v - r * 0.9, u, v + r * 0.9, 1.0)
        ink.disc(u, v, 0.008, 0.8, fill=0)
        ink.line(u, v + r, u + (0.01 if i % 2 else -0.01), v + r * 2.0, 0.7)
    ink.arc(0.0, 0.30, 0.60, 0.90, 200, 300, 1.4)
    ink.arc(0.35, 0.05, 0.95, 0.65, 250, 340, 1.2)
    ink.line(0.52, 0.58, 0.58, 0.48, 1.0)
    ink.poly([(0.58, 0.48), (0.60, 0.44), (0.62, 0.49)], 0, fill=0)


def scene_gaza(ink: Ink) -> None:
    # A broken skyline under smoke and a crescent moon.
    ink.arc(0.66, 0.02, 0.86, 0.22, 300, 200, 1.4)
    for (u0, u1, v0) in [(0.02, 0.16, 0.62), (0.18, 0.30, 0.72), (0.32, 0.42, 0.58), (0.56, 0.70, 0.68), (0.72, 0.86, 0.60), (0.88, 1.0, 0.70)]:
        ink.box(u0, v0, u1, 1.0, 1.2)
        ink.box(u0 + 0.03, v0 + 0.06, u0 + 0.05, v0 + 0.10, 0.6)
        ink.box(u0 + 0.08, v0 + 0.06, u0 + 0.10, v0 + 0.10, 0.6)
    ink.line(0.42, 0.58, 0.44, 0.50, 1.0)
    ink.line(0.44, 0.50, 0.42, 0.44, 0.8)
    for k, base in enumerate((0.44, 0.52, 0.60)):
        pts = []
        for i in range(9):
            v = base - i * 0.055
            u = 0.48 + 0.035 * (1 if i % 2 else -1) + k * 0.02
            pts.append((min(0.98, max(0.02, u)), max(0.02, v)))
        for a, b in zip(pts, pts[1:]):
            ink.line(a[0], a[1], b[0], b[1], 1.1)
    ink.box(0.0, 0.96, 1.0, 1.0, 0.8)


def scene_fire(ink: Ink) -> None:
    # An overturned tanker on a curving ring road, flame above it.
    ink.arc(0.0, 0.52, 0.70, 1.40, 200, 340, 1.2)
    ink.arc(0.28, 0.46, 1.0, 1.34, 200, 340, 1.2)
    ink.box(0.10, 0.70, 0.36, 0.82, 1.4, fill=0)
    ink.box(0.36, 0.68, 0.44, 0.84, 1.4, fill=0)
    ink.disc(0.18, 0.85, 0.033, 1.0, fill=255)
    ink.disc(0.18, 0.85, 0.020, 0.9, fill=0)
    ink.disc(0.38, 0.85, 0.033, 1.0, fill=255)
    ink.disc(0.38, 0.85, 0.020, 0.9, fill=0)
    flame = [(0.20, 0.70), (0.17, 0.56), (0.22, 0.46), (0.24, 0.30), (0.28, 0.42), (0.31, 0.20), (0.35, 0.40), (0.39, 0.34), (0.40, 0.52), (0.44, 0.64)]
    ink.poly(flame, 1.4)
    ink.poly([(0.25, 0.66), (0.28, 0.52), (0.31, 0.46), (0.33, 0.60), (0.34, 0.67)], 0, fill=0)
    for i in range(3):
        ink.line(0.48 + i * 0.05, 0.62 - i * 0.06, 0.52 + i * 0.05, 0.50 - i * 0.06, 0.8)
    ink.box(0.0, 0.92, 1.0, 0.96, 0.8)


def scene_gulf(ink: Ink) -> None:
    # A tanker in a narrow strait, with a drone and a burst.
    ink.line(0.0, 0.10, 0.38, 0.18, 1.0)
    ink.line(0.62, 0.16, 1.0, 0.06, 1.0)
    hull = [(0.10, 0.62), (0.62, 0.62), (0.70, 0.74), (0.06, 0.74)]
    ink.poly(hull, 1.5)
    ink.box(0.16, 0.50, 0.34, 0.62, 1.2)
    ink.box(0.36, 0.44, 0.46, 0.62, 1.2)
    ink.line(0.46, 0.44, 0.46, 0.34, 1.0)
    for i in range(4):
        ink.line(0.12 + i * 0.13, 0.66, 0.12 + i * 0.13, 0.72, 0.7)
    ink.line(0.0, 0.80, 1.0, 0.80, 0.9)
    for i in range(5):
        ink.arc(0.06 + i * 0.2, 0.80, 0.18 + i * 0.2, 0.90, 190, 350, 0.8)
    ink.line(0.74, 0.30, 0.86, 0.24, 1.0)
    ink.line(0.80, 0.33, 0.82, 0.20, 1.0)
    ink.disc(0.80, 0.27, 0.012, 0.8, fill=0)
    burst = []
    for i in range(16):
        import math
        ang = i * math.pi / 8.0
        r = 0.085 if i % 2 == 0 else 0.035
        burst.append((0.90 + r * math.cos(ang), 0.62 + r * math.sin(ang) * 1.2))
    ink.poly(burst, 1.1)


def scene_mumbai(ink: Ink) -> None:
    # A domed harbour gateway with a single candle.
    ink.box(0.04, 0.72, 1.0, 0.86, 1.2)
    ink.box(0.14, 0.34, 0.48, 0.72, 1.4)
    ink.box(0.52, 0.34, 0.86, 0.72, 1.4)
    ink.arc(0.14, 0.20, 0.48, 0.48, 180, 360, 1.4)
    ink.arc(0.52, 0.20, 0.86, 0.48, 180, 360, 1.4)
    ink.line(0.31, 0.17, 0.31, 0.08, 0.9)
    ink.disc(0.31, 0.07, 0.012, 0.8, fill=0)
    ink.arc(0.24, 0.48, 0.38, 0.72, 180, 360, 1.1)
    ink.arc(0.62, 0.48, 0.76, 0.72, 180, 360, 1.1)
    for i in range(7):
        ink.line(0.17 + i * 0.045, 0.36, 0.17 + i * 0.045, 0.44, 0.6)
    ink.line(0.90, 0.72, 0.90, 0.56, 1.6)
    ink.line(0.90, 0.56, 0.90, 0.50, 1.0)
    ink.poly([(0.90, 0.50), (0.885, 0.55), (0.915, 0.55)], 0, fill=0)
    ink.line(0.0, 0.90, 1.0, 0.90, 0.8)
    ink.line(0.0, 0.96, 1.0, 0.96, 0.8)


def scene_probe(ink: Ink) -> None:
    # A rising bar chart under a magnifying glass.
    ink.line(0.04, 0.94, 1.0, 0.94, 1.4)
    ink.line(0.04, 0.94, 0.04, 0.10, 1.2)
    bars = [(0.10, 0.72), (0.22, 0.62), (0.34, 0.52), (0.46, 0.40), (0.58, 0.26)]
    for u, top in bars:
        ink.box(u, top, u + 0.08, 0.94, 1.0, fill=0)
    ink.disc(0.62, 0.26, 0.17, 1.6, fill=255)
    ink.disc(0.62, 0.26, 0.17, 1.6)
    ink.line(0.74, 0.38, 0.88, 0.54, 2.4)
    ink.line(0.60, 0.20, 0.66, 0.30, 0.8)
    ink.line(0.66, 0.18, 0.64, 0.24, 0.8)


def scene_rates(ink: Ink) -> None:
    # A staircase of bars, an up arrow and a microchip.
    ink.line(0.02, 0.94, 0.62, 0.94, 1.3)
    steps = [(0.04, 0.78), (0.14, 0.68), (0.24, 0.56), (0.34, 0.44), (0.44, 0.30)]
    for u, top in steps:
        ink.box(u, top, u + 0.08, 0.92, 1.0, fill=0)
    ink.line(0.08, 0.72, 0.52, 0.20, 1.6)
    ink.poly([(0.52, 0.20), (0.44, 0.24), (0.50, 0.30)], 0, fill=0)
    ink.box(0.66, 0.28, 0.92, 0.54, 1.4)
    ink.box(0.72, 0.34, 0.86, 0.48, 1.0)
    for i in range(4):
        ink.line(0.68 + i * 0.065, 0.28, 0.68 + i * 0.065, 0.22, 0.8)
        ink.line(0.68 + i * 0.065, 0.54, 0.68 + i * 0.065, 0.60, 0.8)
        ink.line(0.66, 0.32 + i * 0.065, 0.60, 0.32 + i * 0.065, 0.8)
        ink.line(0.92, 0.32 + i * 0.065, 0.98, 0.32 + i * 0.065, 0.8)
    for i in range(6):
        ink.line(0.06 + i * 0.10, 0.16, 0.06 + i * 0.10, 0.22, 0.6)


def scene_football(ink: Ink) -> None:
    # A football in flight and a goal with its net.
    cx, cy, r = 0.26, 0.58, 0.155
    ink.disc(cx, cy, r, 2.6)
    # Central pentagon panel.
    pent = [
        (cx + 0.052 * math.cos(math.radians(90 + 72 * i)),
         cy + 0.052 * math.sin(math.radians(90 + 72 * i)))
        for i in range(5)
    ]
    ink.poly(pent, 1.7)
    # Seams from the panel out to the rim, and a midway hexagon ring.
    for i in range(5):
        vx, vy = pent[i]
        dx, dy = vx - cx, vy - cy
        dist = math.hypot(dx, dy) or 1.0
        ink.line(cx + dx / dist * 0.052, cy + dy / dist * 0.052,
                 cx + dx / dist * r, cy + dy / dist * r, 1.3)
    for i in range(5):
        a0 = math.radians(90 + 72 * i + 36)
        a1 = math.radians(90 + 72 * (i + 1) + 36)
        ink.line(cx + 0.094 * math.cos(a0), cy + 0.094 * math.sin(a0),
                 cx + 0.094 * math.cos(a1), cy + 0.094 * math.sin(a1), 1.1)
    # A touch of shading along the lower-left of the ball.
    ink.arc(cx - r, cy - r, cx + r, cy + r, 110, 200, 1.0)
    # A short arc showing the ball is moving.
    ink.arc(0.02, 0.30, 0.34, 0.86, 150, 250, 1.4)
    # The goal frame.
    ink.line(0.70, 0.90, 0.70, 0.22, 2.8)
    ink.line(0.97, 0.90, 0.97, 0.22, 2.8)
    ink.line(0.70, 0.22, 0.97, 0.22, 2.8)
    ink.line(0.70, 0.50, 0.97, 0.50, 1.1)
    # The net: verticals, cross-strands and diagonals.
    for i in range(1, 6):
        u = 0.70 + i * 0.045
        ink.line(u, 0.22, u, 0.50, 1.0)
    for i in range(1, 4):
        v = 0.22 + i * 0.070
        ink.line(0.70, v, 0.97, v, 0.8)
    for i in range(6):
        u = 0.70 + i * 0.045
        ink.line(u, 0.22, u + 0.045, 0.50, 0.7)
    # Frame braces and the goal line.
    ink.line(0.70, 0.22, 0.66, 0.30, 1.6)
    ink.line(0.97, 0.22, 1.00, 0.30, 1.6)
    ink.line(0.0, 0.94, 1.0, 0.94, 1.5)
    ink.disc(0.46, 0.94, 0.012, 1.4, fill=0)


def scene_chess(ink: Ink) -> None:
    # A board edge with two kings facing each other.
    ink.line(0.0, 0.72, 1.0, 0.72, 1.3)
    for i in range(7):
        for j in range(2):
            if (i + j) % 2 == 0:
                ink.box(i / 7.0, 0.72 + j * 0.14, (i + 1) / 7.0, 0.72 + (j + 1) * 0.14, 0.8, fill=0)

    def king(cx: float, base: float, mirrored: bool) -> None:
        ink.line(cx, base - 0.26, cx, base - 0.06, 1.1)
        ink.box(cx - 0.045, base - 0.62, cx + 0.045, base - 0.50, 1.1)
        ink.poly([(cx - 0.045, base - 0.50), (cx + 0.045, base - 0.50), (cx + 0.075, base - 0.40), (cx - 0.075, base - 0.40)], 1.0)
        ink.box(cx - 0.06, base - 0.40, cx + 0.06, base - 0.34, 1.0)
        ink.box(cx - 0.09, base - 0.34, cx + 0.09, base - 0.26, 1.0)
        ink.line(cx, base - 0.62, cx, base - 0.70, 1.2)
        side = -1.0 if mirrored else 1.0
        ink.line(cx, base - 0.67, cx + 0.03 * side, base - 0.67, 1.0)

    king(0.28, 0.72, False)
    king(0.72, 0.72, True)


SCENES: dict[str, Callable[[Ink], None]] = {
    "storm": scene_storm,
    "drones": scene_drones,
    "gaza": scene_gaza,
    "fire": scene_fire,
    "gulf": scene_gulf,
    "mumbai": scene_mumbai,
    "probe": scene_probe,
    "rates": scene_rates,
    "football": scene_football,
    "chess": scene_chess,
}


# --------------------------------------------------------------------------
# The page
# --------------------------------------------------------------------------

# All measurements are final-page pixels (1024x1024).
MARGIN = 28.0
TOP = 22.0
BOTTOM = 1000.0
COL_GAP = 13.0

# Type scale. Body text stays at 13px, the briefs at 10.5px: both remain
# comfortably legible once the 3x canvas is downscaled to 1024px.
T_KICKER = 7.8
T_HEAD = 14.6
T_BODY = 13.4
T_STAT = 9.4
T_NUM_FIG = 23.0
T_NUM_CAP = 9.2
T_BRIEF_HEAD = 9.0
T_BRIEF_BODY = 10.6
T_SMALL = 8.6


class PageLayout:
    """Builds the broadsheet in final-page units; Page scales to the canvas."""

    def __init__(self, page: Page, stories: dict) -> None:
        self.p = page
        self.s = stories
        self.left = MARGIN
        self.right = PAGE - MARGIN
        self.width = self.right - self.left
        self.report: dict[str, float] = {}
        self.errors: list[str] = []

    def guard(self, fn, *args):
        """Run one block; collect fit errors so one render lists them all."""
        try:
            return fn(*args)
        except LayoutError as exc:
            self.errors.append(str(exc))
            return None

    # -- header --------------------------------------------------------
    def header(self, y: float) -> float:
        p = self.p
        p.rule(self.left, y, self.width, 2.4)
        y += 7.0
        name = "THE WORLD IN ONE IMAGE"
        name_font = p.font("bold", 42)
        lines = p.wrap(name, name_font, self.width)
        if len(lines) != 1:
            raise LayoutError("nameplate wrapped to %d lines" % len(lines))
        p.label(self.left, y, lines[0], name_font, self.width, name="nameplate")
        y += 40.0
        p.rule(self.left, y, self.width, 2.6, colour=DEEP_RED)
        y += 4.0
        p.rule(self.left, y, self.width, 1.0)
        y += 8.0

        date_font = p.font("bold", 11.2)
        p.label(self.left, y, self.s["date"], date_font, self.width * 0.5, name="dateline")
        tag = "All the world news that fits in one image"
        tag_font = p.font("italic", 11.2)
        tw = p.measure(tag, tag_font)
        p.label(self.right - tw, y, tag, tag_font, tw + 0.5, name="datetag")
        y += 13.5

        strip = "10 LEADS \u00b7 8 NUMBERS \u00b7 18 BRIEFS \u2014 FOUR CONTINENTS, ONE DAY"
        sf = p.font("bold", T_SMALL)
        p.label(self.left, y, strip, sf, self.width, name="breadth", tracking=0.6)
        y += 11.5
        p.rule(self.left, y, self.width, 1.0)
        return y + 8.0

    # -- one illustrated lead ------------------------------------------
    # The illustration sits beside the kicker and headline; the body runs the
    # full column width below, then the bold stat closes the block. This
    # keeps a ~30-word body at three comfortable lines in a 470px column.
    ART_W, ART_H, ART_GAP = 120.0, 50.0, 9.0
    LEAD_BODY_LINES = 3

    def lead_plan(self, w: float, item: dict) -> dict:
        """Measure one lead without drawing: every block's height, in order."""
        p = self.p
        text_w = w - self.ART_W - self.ART_GAP
        kicker_font = p.font("bold", T_KICKER)
        k_w = p.measure(item["kicker"], kicker_font) + 0.8 * (len(item["kicker"]) - 1)
        if k_w > text_w:
            raise LayoutError("kicker too wide beside the art: %r" % item["kicker"])

        head_font = p.font("bold", T_HEAD)
        head_lines = p.wrap(item["headline"], head_font, text_w)
        if len(head_lines) > 2:
            raise LayoutError("lead headline needs %d lines: %r" % (len(head_lines), item["headline"]))
        head_h = len(head_lines) * 15.4
        if 10.2 + head_h > self.ART_H:
            raise LayoutError("kicker and headline are taller than the art row")

        body_font = p.font("regular", T_BODY)
        body_lines = p.wrap(item["body"], body_font, w)
        if len(body_lines) > self.LEAD_BODY_LINES:
            raise LayoutError(
                "lead body is %d lines, max %d: %r"
                % (len(body_lines), self.LEAD_BODY_LINES, item["body"])
            )
        body_h = len(body_lines) * 14.4

        stat = item["stat"].upper()
        stat_font = p.font("bold", T_STAT)
        s_w = p.measure(stat, stat_font) + 0.4 * (len(stat) - 1)
        if s_w > w:
            raise LayoutError("stat line too wide: %r" % stat)

        return {
            "kicker_h": 10.2,
            "head_h": head_h,
            "body_h": body_h,
            "body_lines": len(body_lines),
            "stat_h": 10.6,
            "total": self.ART_H + 1.4 + body_h + 1.6 + 10.6 + 6.6,
        }

    def draw_lead(self, x: float, y: float, w: float, item: dict) -> float:
        p = self.p
        plan = self.lead_plan(w, item)
        text_w = w - self.ART_W - self.ART_GAP

        art = Rect(x + w - self.ART_W, y, self.ART_W, self.ART_H, "lead-art")
        p.register(art, check_overlap=True)

        p.label(x, y, item["kicker"], p.font("bold", T_KICKER), text_w, name="kicker", tracking=0.8)
        p.para(
            x,
            y + plan["kicker_h"],
            text_w,
            item["headline"],
            p.font("bold", T_HEAD),
            15.4,
            plan["head_h"],
            name="lead-headline",
        )

        ink = Ink(p, art, colour=STEEL, wash=STEEL_WASH) if item["scene"] == "storm" else Ink(p, art)
        SCENES[item["scene"]](ink)
        ink.paste()

        y += self.ART_H + 1.4
        p.para(x, y, w, item["body"], p.font("regular", T_BODY), 14.4, plan["body_h"], name="lead-body")
        y += plan["body_h"] + 1.6
        p.label(x, y, item["stat"].upper(), p.font("bold", T_STAT), w, name="lead-stat", tracking=0.4)
        return y + plan["stat_h"] + 6.6

    def leads(self, y: float) -> float:
        p = self.p
        col_w = (self.width - COL_GAP) / 2.0
        rows = 5
        cx = self.left + col_w + COL_GAP / 2.0

        heights: list[float] = []
        for i in range(rows):
            pair = self.s["leads"][i * 2:i * 2 + 2]
            try:
                heights.append(max(self.lead_plan(col_w, it)["total"] for it in pair))
            except LayoutError as exc:
                self.errors.append(str(exc))
                heights.append(96.0)

        total = sum(heights) + 3.0 * (rows - 1)
        p.vrule(cx - 0.35, y + 2.0, total, 0.7)
        for i in range(rows):
            top = y
            for col in range(2):
                item = self.s["leads"][i * 2 + col]
                x = self.left + col * (col_w + COL_GAP)
                self.guard(self.draw_lead, x, top, col_w, item)
            y += heights[i]
            if i < rows - 1:
                p.rule(self.left, y - 4.0, self.width, 0.7)
                y += 3.0
        return y

    # -- numbers strip --------------------------------------------------
    def numbers(self, y: float) -> float:
        p = self.p
        p.rule(self.left, y, self.width, 2.0)
        y += 4.0
        p.label(self.left, y, "THE DAY IN NUMBERS", p.font("bold", 9.6), self.width, name="numbers-head", tracking=1.1, colour=OCHRE)
        y += 13.0

        cell = self.width / 8.0
        bottom = y
        for i, item in enumerate(self.s["numbers"]):
            x = self.left + i * cell
            fig_font = p.font("bold", T_NUM_FIG)
            p.label(x + 3.0, y, item["figure"], fig_font, cell - 6.0, name="number-figure", colour=OCHRE)
            cy = y + 23.0
            cap = p.wrap(item["caption"], p.font("regular", T_NUM_CAP), cell - 7.0)
            if len(cap) > 2:
                raise LayoutError("number caption needs %d lines: %r" % (len(cap), item["caption"]))
            p.para(x + 3.0, cy, cell - 7.0, item["caption"], p.font("regular", T_NUM_CAP), 10.2, 20.4, name="number-caption")
            bottom = max(bottom, cy + len(cap) * 10.2)
            if i:
                p.vrule(x - 0.4, y - 1.0, 30.0, 0.7)
        y = bottom + 3.0
        p.rule(self.left, y, self.width, 2.0)
        return y + 6.0

    # -- briefs ---------------------------------------------------------
    def briefs(self, y: float) -> float:
        p = self.p
        p.label(self.left, y, "AROUND THE WORLD \u2014 18 BRIEFS", p.font("bold", 9.6), self.width, name="briefs-head", tracking=1.1, colour=OCHRE)
        y += 13.0
        p.rule(self.left, y, self.width, 1.4)
        y += 5.0

        cw = (self.width - 2 * COL_GAP) / 3.0
        starts = [0, 6, 12]
        bottom = y
        for c, first in enumerate(starts):
            x = self.left + c * (cw + COL_GAP)
            if c:
                p.vrule(x - COL_GAP / 2.0 - 0.35, y - 2.0, 190.0, 0.7)
            yy = y
            for item in self.s["briefs"][first:first + 6]:
                yy = self.guard(self.brief, x, yy, cw, item) or (yy + 13.0)
            bottom = max(bottom, yy)
        return bottom

    def brief(self, x: float, yy: float, cw: float, item: dict) -> float:
        p = self.p
        p.label(x, yy, item["headline"], p.font("bold", T_BRIEF_HEAD), cw, name="brief-head", tracking=0.35)
        yy += 10.0
        lines = p.wrap(item["body"], p.font("regular", T_BRIEF_BODY), cw)
        if len(lines) > 3:
            raise LayoutError("brief needs %d lines: %r" % (len(lines), item["body"]))
        p.para(x, yy, cw, item["body"], p.font("regular", T_BRIEF_BODY), 11.8, 35.4, name="brief-body")
        return yy + len(lines) * 11.8 + 5.0

    # -- date check + footer -------------------------------------------
    def date_check(self, y: float) -> float:
        p = self.p
        p.rule(self.left, y, self.width, 0.9)
        y += 6.0
        p.label(self.left, y, "DATE CHECK", p.font("bold", 8.8), 80.0, name="datecheck-head", tracking=1.0, colour=OCHRE)
        x = self.left + 80.0
        text = (
            "US growth revision appeared 25 November; the president's inquiry followed. "
            "A 25 November Gaza strike killed security chief Abu al-Aouf. Macy's "
            "announced postponement on 25 November; storm and parade day are today, "
            "26 November."
        )
        lines = p.wrap(text, p.font("italic", 8.6), self.width - 80.0)
        if len(lines) > 3:
            raise LayoutError("date check needs %d lines" % len(lines))
        p.para(x, y - 1.0, self.width - 80.0, text, p.font("italic", 8.6), 10.2, 31.0, name="datecheck-body")
        y += len(lines) * 10.2 + 4.0
        return y

    def footer(self, y: float) -> float:
        p = self.p
        text = (
            "Everything here happened or was reported Thursday 26 November 2026; "
            "disputed claims are attributed. Reporting: Reuters, AP, "
            "BBC, BEA, Bank of Korea, Egypt's health ministry, Ukrainian Air Force."
        )
        lines = p.wrap(text, p.font("italic", 8.2), self.width)
        if len(lines) > 2:
            raise LayoutError("footer needs %d lines" % len(lines))
        p.para(self.left, y, self.width, text, p.font("italic", 8.2), 9.8, 19.8, name="footer")
        return y + len(lines) * 9.8


def render_page(stories: dict) -> Page:
    page = Page(W)
    lay = PageLayout(page, stories)
    y = lay.header(TOP)
    y0 = y
    y = lay.leads(y)
    y = lay.numbers(y + 4.0)
    y = lay.briefs(y + 2.0)
    y = lay.date_check(y + 6.0)
    y = lay.footer(y + 8.0)
    lay.report["content_bottom"] = y
    page.report = lay.report
    if y > BOTTOM:
        lay.errors.append("page overflows the bottom margin: content ends at %.1f px, margin at %.1f" % (y, BOTTOM))
    if lay.errors:
        raise LayoutError("\n  ".join(["layout failed with %d problem(s):" % len(lay.errors)] + lay.errors))
    return page


def count_words(node) -> int:
    """Words in the supplied content model (kept for the run summary)."""
    if isinstance(node, str):
        return _word_count(node)
    if isinstance(node, dict):
        return sum(count_words(v) for k, v in node.items() if k != "scene")
    if isinstance(node, list):
        return sum(count_words(v) for v in node)
    return 0


def save(page: Page, out_dir: str) -> str:
    os.makedirs(out_dir, exist_ok=True)
    small = page.img.resize((PAGE, PAGE), Image.LANCZOS)
    path = os.path.join(out_dir, "entry.png")
    small.save(path, format="PNG", optimize=True)
    limit = 1024 * 1024
    if os.path.getsize(path) > limit:
        quant = small.quantize(colors=256, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
        quant.save(path, format="PNG", optimize=True)
        if os.path.getsize(path) > limit:
            raise RuntimeError(
                "entry.png is %d bytes even after quantisation (limit %d)"
                % (os.path.getsize(path), limit)
            )
    return path


def main() -> None:
    with open(STORIES_PATH, "r", encoding="utf-8") as fh:
        stories = json.load(fh)
    page = render_page(stories)
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", os.getcwd())
    path = save(page, out_dir)
    size = os.path.getsize(path)
    print(
        "wrote %s (%d bytes, 1024x1024, total visible words: %d)"
        % (path, size, page.words)
    )


if __name__ == "__main__":
    main()
