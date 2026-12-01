"""Random anthropomorphic 2D phantoms in Hounsfield units.

Two families are generated from simple shapes plus smooth random texture:

* ``abdomen``: body with subcutaneous fat, liver, spleen, kidneys, aorta,
  vertebra, occasional bowel gas, and low-contrast liver lesions. This family
  is used for training and in-distribution testing.
* ``thorax``: body with lungs (parenchymal texture and vessels), heart,
  descending aorta, vertebra and ribs, and lung nodules. It is used only as a
  structurally shifted test set.

Phantoms are rendered on a grid ``factor`` times finer than the
reconstruction grid (to simulate data without an "inverse crime"); the
ground truth on the reconstruction grid is the block average of the fine image.
Image rows increase towards the patient's back; image left is patient right.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.ndimage import gaussian_filter

from .projector import Geometry


@dataclass
class Ellipse:
    cx: float
    cy: float
    a: float
    b: float
    phi: float = 0.0  # rotation (rad)

    def mask(self, X: np.ndarray, Y: np.ndarray) -> np.ndarray:
        c, s = np.cos(self.phi), np.sin(self.phi)
        xr = (X - self.cx) * c + (Y - self.cy) * s
        yr = -(X - self.cx) * s + (Y - self.cy) * c
        return (xr / self.a) ** 2 + (yr / self.b) ** 2 <= 1.0


@dataclass
class Phantom:
    fine: np.ndarray  # HU on the fine grid
    truth: np.ndarray  # HU on the reconstruction grid (block average)
    masks: dict[str, np.ndarray] = field(default_factory=dict)  # on the reconstruction grid
    meta: dict = field(default_factory=dict)


def grid(g: Geometry, factor: int) -> tuple[np.ndarray, np.ndarray]:
    n, dx = g.n * factor, g.dx / factor
    c = (np.arange(n) - (n - 1) / 2) * dx
    Y, X = np.meshgrid(c, c, indexing="ij")
    return X, Y


def block_mean(a: np.ndarray, f: int) -> np.ndarray:
    n = a.shape[0] // f
    return a.reshape(n, f, n, f).mean(axis=(1, 3))


def smooth_field(rng: np.random.Generator, shape, sigma_px: float) -> np.ndarray:
    f = gaussian_filter(rng.standard_normal(shape), sigma_px, mode="wrap")
    return f / (f.std() + 1e-12)


class _Canvas:
    def __init__(self, g: Geometry, factor: int):
        self.g, self.factor = g, factor
        self.X, self.Y = grid(g, factor)
        self.img = np.full(self.X.shape, -1000.0)
        self.masks: dict[str, np.ndarray] = {}

    def paint(self, name: str | None, e: Ellipse, hu: float, within: np.ndarray | None = None) -> np.ndarray:
        m = e.mask(self.X, self.Y)
        if within is not None:
            m &= within
        self.img[m] = hu
        if name:
            self.masks[name] = self.masks.get(name, np.zeros_like(m)) | m
            for k in self.masks:  # later shapes occlude earlier organs
                if k != name:
                    self.masks[k] &= ~m
        return m

    def texture(self, rng, region: np.ndarray, amp_hu: float, sigma_mm: float) -> None:
        if amp_hu <= 0 or not region.any():
            return
        sig = sigma_mm / (self.g.dx / self.factor)
        self.img[region] += amp_hu * smooth_field(rng, self.img.shape, sig)[region]

    def finish(self, meta: dict) -> Phantom:
        f = self.factor
        truth = block_mean(self.img, f)
        masks = {k: block_mean(v.astype(float), f) > 0.999 for k, v in self.masks.items()}
        return Phantom(self.img.astype(np.float32), truth.astype(np.float32), masks, meta)


def _place_disks(rng, c: _Canvas, region: np.ndarray, k: int, r_rng, contrast_rng, name: str,
                 sign_choices=(-1, 1)) -> list[dict]:
    """Add up to k disks fully inside ``region`` (fine grid), each with random contrast."""
    out = []
    ys, xs = np.nonzero(region)
    if len(xs) == 0:
        return out
    dxf = c.g.dx / c.factor
    n = c.X.shape[0]
    for _ in range(k):
        for _attempt in range(50):
            i = rng.integers(len(xs))
            cx, cy = c.X[ys[i], xs[i]], c.Y[ys[i], xs[i]]
            r = rng.uniform(*r_rng)
            # all points within r + 2 mm must lie in region
            rr = int(np.ceil((r + 2) / dxf))
            y0, x0 = ys[i], xs[i]
            if y0 - rr < 0 or x0 - rr < 0 or y0 + rr >= n or x0 + rr >= n:
                continue
            sub = region[y0 - rr:y0 + rr + 1, x0 - rr:x0 + rr + 1]
            yy, xx = np.mgrid[-rr:rr + 1, -rr:rr + 1] * dxf
            if not sub[(xx**2 + yy**2) <= (r + 2) ** 2].all():
                continue
            con = rng.choice(sign_choices) * rng.uniform(*contrast_rng)
            m = Ellipse(cx, cy, r, r).mask(c.X, c.Y)
            c.img[m] += con
            c.masks[name] = c.masks.get(name, np.zeros_like(m)) | m
            out.append(dict(cx=float(cx), cy=float(cy), r=float(r), contrast=float(con)))
            break
    return out


def abdomen(rng: np.random.Generator, g: Geometry, factor: int = 2, n_lesions: int | None = None,
            texture_scale: float = 1.0) -> Phantom:
    c = _Canvas(g, factor)
    a, b = rng.uniform(125, 155), rng.uniform(90, 115)
    cy0 = rng.uniform(-5, 10)
    rot = rng.uniform(-0.05, 0.05)
    fat_t = rng.uniform(6, 20)
    body = c.paint("fat", Ellipse(0, cy0, a, b, rot), rng.uniform(-110, -85))
    c.paint("muscle", Ellipse(0, cy0, a - fat_t, b - fat_t, rot), rng.uniform(35, 55), within=body)
    inner_a, inner_b = a - fat_t - rng.uniform(8, 14), b - fat_t - rng.uniform(6, 12)
    # visceral fat as soft background inside the abdominal wall
    c.paint("fat", Ellipse(0, cy0 + 5, inner_a, inner_b * 0.9, rot), rng.uniform(-100, -70), within=body)
    s = inner_a / 110.0
    liver = c.paint("liver", Ellipse(-38 * s + rng.uniform(-6, 6), cy0 - 8 + rng.uniform(-6, 6),
                                     rng.uniform(55, 72) * s, rng.uniform(45, 60) * s, rng.uniform(-0.6, 0.2)),
                    rng.uniform(50, 75), within=body)
    c.paint("spleen", Ellipse(62 * s + rng.uniform(-6, 6), cy0 + 20 + rng.uniform(-5, 5),
                              rng.uniform(18, 28) * s, rng.uniform(30, 42) * s, rng.uniform(-0.8, -0.3)),
            rng.uniform(40, 60), within=body)
    kid = rng.uniform(25, 160)  # unenhanced to corticomedullary enhancement
    for sx in (-1, 1):
        c.paint("kidney", Ellipse(sx * rng.uniform(42, 52) * s, cy0 + rng.uniform(35, 48) * s,
                                  rng.uniform(16, 22) * s, rng.uniform(24, 32) * s, sx * rng.uniform(0.2, 0.6)),
                kid + rng.uniform(-10, 10), within=body)
    vy = cy0 + b - fat_t - rng.uniform(32, 42)
    c.paint("bone", Ellipse(0, vy, rng.uniform(17, 22), rng.uniform(14, 18)), rng.uniform(700, 1000), within=body)
    c.paint("bone_marrow", Ellipse(0, vy, rng.uniform(13, 16), rng.uniform(10, 13)), rng.uniform(200, 350), within=body)
    c.paint("bone", Ellipse(0, vy + rng.uniform(24, 28), rng.uniform(6, 9), rng.uniform(8, 11)), rng.uniform(600, 900), within=body)
    c.paint("vessel", Ellipse(rng.uniform(5, 14), vy - rng.uniform(26, 32), *(rng.uniform(9, 13),) * 2),
            rng.uniform(120, 300), within=body)
    c.paint("vessel", Ellipse(rng.uniform(-28, -18), vy - rng.uniform(22, 30), rng.uniform(9, 13), rng.uniform(7, 10)),
            rng.uniform(80, 200), within=body)
    for _ in range(rng.integers(0, 4)):  # bowel gas
        c.paint("gas", Ellipse(rng.uniform(-20, 70) * s, cy0 + rng.uniform(-60, 0) * s,
                               rng.uniform(3, 12), rng.uniform(3, 9), rng.uniform(0, np.pi)),
                rng.uniform(-1000, -900), within=c.masks.get("fat", body) & ~c.masks["liver"])
    t = texture_scale
    c.texture(rng, c.masks["liver"], t * rng.uniform(4, 10), rng.uniform(1.5, 4))
    c.texture(rng, c.masks["spleen"], t * rng.uniform(3, 8), rng.uniform(1.5, 4))
    c.texture(rng, c.masks["muscle"], t * rng.uniform(3, 8), rng.uniform(1.0, 3))
    c.texture(rng, c.masks["fat"], t * rng.uniform(3, 10), rng.uniform(2, 6))
    k = rng.integers(0, 4) if n_lesions is None else n_lesions
    les = _place_disks(rng, c, c.masks["liver"], k, (2.5, 10.0), (10, 40), "lesion")
    return c.finish(dict(family="abdomen", lesions=les))


def thorax(rng: np.random.Generator, g: Geometry, factor: int = 2) -> Phantom:
    c = _Canvas(g, factor)
    a, b = rng.uniform(140, 170), rng.uniform(95, 120)
    cy0 = rng.uniform(-5, 10)
    fat_t = rng.uniform(5, 15)
    body = c.paint("fat", Ellipse(0, cy0, a, b), rng.uniform(-110, -85))
    c.paint("muscle", Ellipse(0, cy0, a - fat_t, b - fat_t), rng.uniform(35, 55), within=body)
    for sx in (-1, 1):
        c.paint("lung", Ellipse(sx * rng.uniform(55, 68), cy0 + rng.uniform(-5, 8), rng.uniform(42, 55),
                                rng.uniform(68, 82), sx * rng.uniform(0.0, 0.25)),
                rng.uniform(-880, -820), within=body)
    c.paint("heart", Ellipse(rng.uniform(5, 22), cy0 - rng.uniform(5, 20), rng.uniform(40, 52), rng.uniform(32, 42),
                             rng.uniform(-0.6, -0.2)), rng.uniform(35, 60), within=body)
    vy = cy0 + b - fat_t - rng.uniform(28, 36)
    c.paint("vessel", Ellipse(rng.uniform(12, 22), vy - rng.uniform(22, 28), *(rng.uniform(10, 14),) * 2),
            rng.uniform(40, 250), within=body)
    c.paint("bone", Ellipse(0, vy, rng.uniform(16, 20), rng.uniform(13, 17)), rng.uniform(700, 1000), within=body)
    c.paint("bone_marrow", Ellipse(0, vy, rng.uniform(12, 15), rng.uniform(9, 12)), rng.uniform(200, 350), within=body)
    n_rib = rng.integers(8, 13)
    for ang in np.linspace(0.25, 2 * np.pi - 0.25, n_rib) + rng.uniform(-0.1, 0.1):
        ra, rb = a - fat_t - 8, b - fat_t - 8
        c.paint("bone", Ellipse(ra * np.sin(ang), cy0 - rb * np.cos(ang), rng.uniform(4, 7), rng.uniform(3, 5), ang),
                rng.uniform(600, 900), within=body)
    lung = c.masks["lung"].copy()
    c.texture(rng, lung, rng.uniform(25, 50), rng.uniform(1.0, 2.5))
    for _ in range(rng.integers(30, 60)):  # vessels in lung
        ys, xs = np.nonzero(lung)
        i = rng.integers(len(xs))
        r = rng.uniform(1.0, 3.5)
        m = Ellipse(c.X[ys[i], xs[i]], c.Y[ys[i], xs[i]], r, r * rng.uniform(1, 2.5), rng.uniform(0, np.pi)).mask(c.X, c.Y)
        c.img[m & lung] = rng.uniform(0, 60)
    c.texture(rng, c.masks["heart"], rng.uniform(3, 8), rng.uniform(1.5, 4))
    c.texture(rng, c.masks["muscle"], rng.uniform(3, 8), rng.uniform(1.0, 3))
    c.texture(rng, c.masks["fat"], rng.uniform(3, 10), rng.uniform(2, 6))
    k = rng.integers(0, 4)
    nod = []
    for _ in range(k):  # solid nodules
        ys, xs = np.nonzero(lung)
        i = rng.integers(len(xs))
        r = rng.uniform(2.0, 7.0)
        m = Ellipse(c.X[ys[i], xs[i]], c.Y[ys[i], xs[i]], r, r).mask(c.X, c.Y)
        c.img[m] = rng.uniform(-20, 60)
        c.masks["lesion"] = c.masks.get("lesion", np.zeros_like(m)) | m
        nod.append(dict(cx=float(c.X[ys[i], xs[i]]), cy=float(c.Y[ys[i], xs[i]]), r=float(r)))
    return c.finish(dict(family="thorax", lesions=nod))


def make(family: str, seed: int, g: Geometry, factor: int = 2, **kw) -> Phantom:
    rng = np.random.default_rng(seed)
    return {"abdomen": abdomen, "thorax": thorax}[family](rng, g, factor, **kw)


# --------------------------------------------------------------------------- #
# Task phantoms for image-quality measurement (fixed anatomy).
# --------------------------------------------------------------------------- #

def qa_abdomen(g: Geometry, factor: int = 2, anatomy_seed: int = 9001, texture_seed: int | None = None,
               rods: tuple = (), lesion: dict | None = None) -> Phantom:
    """Fixed abdominal anatomy with optional rods/lesion inserted in the liver.

    Anatomy and organ values come from ``anatomy_seed`` (no lesions). If
    ``texture_seed`` is given, the organ textures are redrawn from it (used to
    vary the background across observer-study realisations); otherwise the
    anatomy's own texture is kept. ``rods`` is a sequence of
    (cx, cy, r, contrast_hu); ``lesion`` is dict(cx, cy, r, contrast_hu).
    """
    rng = np.random.default_rng(anatomy_seed)
    if texture_seed is None:
        p = abdomen(rng, g, factor, n_lesions=0)
        img = p.fine.astype(np.float64)
    else:
        p0 = abdomen(rng, g, factor, n_lesions=0, texture_scale=0.0)
        img = p0.fine.astype(np.float64)
        trng = np.random.default_rng(texture_seed)
        c = _Canvas(g, factor)
        c.img = img
        fine_masks = _fine_masks(p0, factor)
        c.texture(trng, fine_masks["liver"], 7.0, 2.5)
        c.texture(trng, fine_masks["spleen"], 5.0, 2.5)
        c.texture(trng, fine_masks["muscle"], 5.0, 2.0)
        c.texture(trng, fine_masks["fat"], 6.0, 4.0)
        p = p0
    X, Y = grid(g, factor)
    meta = dict(p.meta)
    for (cx, cy, r, con) in rods:
        img[Ellipse(cx, cy, r, r).mask(X, Y)] += con
    if lesion is not None:
        img[Ellipse(lesion["cx"], lesion["cy"], lesion["r"], lesion["r"]).mask(X, Y)] += lesion["contrast_hu"]
    meta.update(rods=list(rods), lesion=lesion)
    return Phantom(img.astype(np.float32), block_mean(img, factor).astype(np.float32), p.masks, meta)


def _fine_masks(p: Phantom, factor: int) -> dict[str, np.ndarray]:
    return {k: np.kron(v, np.ones((factor, factor))).astype(bool) for k, v in p.masks.items()}


def liver_center(g: Geometry, anatomy_seed: int = 9001) -> tuple[float, float, float]:
    """Centroid of the QA phantom's liver (mm) and the radius of the largest inscribed disk there."""
    from scipy.ndimage import distance_transform_edt
    p = qa_abdomen(g, 1, anatomy_seed)
    m = p.masks["liver"]
    d = distance_transform_edt(m) * g.dx
    iy, ix = np.unravel_index(np.argmax(d), d.shape)
    c = (np.arange(g.n) - (g.n - 1) / 2) * g.dx
    return float(c[ix]), float(c[iy]), float(d[iy, ix])
