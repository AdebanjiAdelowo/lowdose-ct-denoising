"""Differentiable 2D parallel-beam projector, its exact adjoint, and FBP.

Conventions
-----------
* Images are tensors of shape ``[B, 1, n, n]`` holding linear attenuation
  coefficients in 1/mm; the pixel size is ``dx`` mm.
* Sinograms have shape ``[B, 1, V, m]``: ``V`` views equally spaced over
  [0, pi) and ``m`` detector bins of pitch ``dx``. ``m`` is the padded image
  size, large enough that the rotated image never leaves the detector.
* The forward projection of view ``v`` rotates the (zero-padded) image by
  ``theta_v`` with bilinear interpolation and sums along rows, multiplied by
  ``dx``: a Riemann sum of the line integral with step ``dx``.
* The adjoint is the exact transpose of that discrete linear operator,
  obtained as its vector-Jacobian product, so ``<Ax, y> = <x, A^T y>`` holds
  to rounding error. Both operators are wrapped as autograd functions whose
  backward passes are each other, so they can be used inside networks.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class Geometry:
    n: int = 256  # image size (pixels)
    dx: float = 1.4  # pixel size and detector pitch (mm)
    n_views: int = 360  # views over 180 degrees
    view_chunk: int = 60  # views processed per grid_sample call
    n_det: int = 0  # detector bins = padded image size; 0 selects the smallest valid size

    @property
    def m(self) -> int:
        """Padded image size = number of detector bins (same parity as n)."""
        if self.n_det:
            assert self.n_det >= self.n and (self.n_det - self.n) % 2 == 0
            return self.n_det
        m = math.ceil(self.n * math.sqrt(2.0)) + 2
        if (m - self.n) % 2:
            m += 1
        return m

    @property
    def pad(self) -> int:
        return (self.m - self.n) // 2

    @property
    def angles(self) -> torch.Tensor:
        return torch.arange(self.n_views, dtype=torch.float64) * math.pi / self.n_views

    def fine(self, factor: int = 2) -> "Geometry":
        """Geometry on a grid ``factor`` times finer, with the same field of view."""
        return Geometry(self.n * factor, self.dx / factor, self.n_views, self.view_chunk,
                        n_det=self.m * factor)


def _grids(g: Geometry, v0: int, v1: int, dtype, device) -> torch.Tensor:
    """Sampling grids [v1-v0, m, m, 2] for views v0..v1-1 (rows: along ray, cols: detector)."""
    m = g.m
    # normalised pixel-centre coordinates for align_corners=False
    c = (torch.arange(m, dtype=torch.float64) * 2 + 1) / m - 1
    t, u = torch.meshgrid(c, c, indexing="ij")
    th = g.angles[v0:v1]
    cos, sin = torch.cos(th)[:, None, None], torch.sin(th)[:, None, None]
    xs = u[None] * cos - t[None] * sin
    ys = u[None] * sin + t[None] * cos
    return torch.stack([xs, ys], dim=-1).to(dtype=dtype, device=device)


def _project_raw(x: torch.Tensor, g: Geometry) -> torch.Tensor:
    # Views go along the batch dimension: grid_sample (and its backward, used for
    # the adjoint) is parallelised over the batch on CPU.
    b = x.shape[0]
    p = g.pad
    xp = F.pad(x, (p, p, p, p))
    out = []
    for v0 in range(0, g.n_views, g.view_chunk):
        v1 = min(v0 + g.view_chunk, g.n_views)
        nv = v1 - v0
        grid = _grids(g, v0, v1, x.dtype, x.device).repeat(b, 1, 1, 1)
        inp = xp.repeat_interleave(nv, dim=0)
        s = F.grid_sample(inp, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
        out.append(s.sum(dim=2).reshape(b, 1, nv, g.m))
    return torch.cat(out, dim=2) * g.dx


def _backproject_raw(y: torch.Tensor, g: Geometry) -> torch.Tensor:
    x0 = torch.zeros(y.shape[0], 1, g.n, g.n, dtype=y.dtype, device=y.device, requires_grad=True)
    with torch.enable_grad():
        ax = _project_raw(x0, g)
        (at,) = torch.autograd.grad(ax, x0, grad_outputs=y.detach())
    return at


class _Project(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, g):
        ctx.g = g
        return _project_raw(x.detach(), g)

    @staticmethod
    def backward(ctx, gy):
        return _Backproject.apply(gy, ctx.g), None


class _Backproject(torch.autograd.Function):
    @staticmethod
    def forward(ctx, y, g):
        ctx.g = g
        return _backproject_raw(y.detach(), g)

    @staticmethod
    def backward(ctx, gx):
        return _Project.apply(gx, ctx.g), None


def project(x: torch.Tensor, g: Geometry) -> torch.Tensor:
    """Forward projection A x (line integrals, same units as x times mm)."""
    return _Project.apply(x, g)


def backproject(y: torch.Tensor, g: Geometry) -> torch.Tensor:
    """Exact adjoint A^T y."""
    return _Backproject.apply(y, g)


def ramp_filter(g: Geometry, cutoff: float = 1.0, window: str = "hann",
                dtype=torch.float32, device=None) -> torch.Tensor:
    """Frequency response of the band-limited (Ram-Lak) ramp times an apodisation window.

    Uses the spatial-domain discrete ramp of Kak & Slaney (eq. 61), which has the
    correct DC response, so uniform regions are reconstructed without offset.
    ``cutoff`` is the window cutoff as a fraction of the Nyquist frequency.
    """
    m = g.m
    size = 1 << (2 * m - 1).bit_length()
    k = torch.arange(size, dtype=torch.float64)
    k = torch.where(k <= size // 2, k, k - size)
    h = torch.zeros(size, dtype=torch.float64)
    h[k == 0] = 1.0 / (4 * g.dx**2)
    odd = (k.abs() % 2) == 1
    h[odd] = -1.0 / (math.pi**2 * k[odd] ** 2 * g.dx**2)
    H = torch.fft.rfft(h).real * g.dx  # convolution integral ~ dx * sum
    f = torch.fft.rfftfreq(size, d=1.0) * 2  # fraction of Nyquist, 0..1
    if window == "hann":
        w = torch.where(f <= cutoff, 0.5 * (1 + torch.cos(math.pi * f / cutoff)), torch.zeros_like(f))
    elif window == "none":
        w = (f <= cutoff).to(torch.float64)
    else:
        raise ValueError(window)
    return (H * w).to(dtype=dtype, device=device)


def fbp(sino: torch.Tensor, g: Geometry, cutoff: float = 1.0, window: str = "hann") -> torch.Tensor:
    """Filtered back-projection of a post-log sinogram [B,1,V,m] -> image [B,1,n,n] (1/mm)."""
    m = g.m
    H = ramp_filter(g, cutoff, window, sino.dtype, sino.device)
    size = 2 * (H.shape[0] - 1)
    q = torch.fft.irfft(torch.fft.rfft(sino, n=size, dim=-1) * H, n=size, dim=-1)[..., :m]
    return backproject(q, g) * (math.pi / (g.n_views * g.dx))
