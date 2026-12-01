"""Classical reconstructions: FBP and penalised weighted least squares (PWLS).

Images are handled in HU on the reconstruction grid. PWLS minimises

    Phi(x) = 1/2 sum_i (w_i / I0) ([A mu(x)]_i - p_i)^2 + beta * sum_{j~k} c_jk psi(x_j - x_k)

with mu(x) = MU_WATER (1 + x / 1000), statistical weights w_i, an
8-neighbourhood (diagonals weighted 1/sqrt(2)) and the hyperbolic potential
psi(t) = delta^2 (sqrt(1 + (t/delta)^2) - 1), which is quadratic for
|t| << delta (HU) and linear for |t| >> delta, so edges are preserved.
"""

from __future__ import annotations

import math

import torch

from .physics import MU_WATER, mu_to_hu
from .projector import Geometry, backproject, fbp, project

_OFFSETS = ((0, 1, 1.0), (1, 0, 1.0), (1, 1, 1 / math.sqrt(2)), (1, -1, 1 / math.sqrt(2)))


def fbp_hu(sino: torch.Tensor, g: Geometry, cutoff: float = 1.0) -> torch.Tensor:
    return mu_to_hu(fbp(sino, g, cutoff=cutoff))


def hyperbolic_penalty(x: torch.Tensor, delta: float) -> torch.Tensor:
    """Sum over the batch of the edge-preserving roughness penalty of HU images [B,1,n,n]."""
    tot = x.new_zeros(())
    for dy, dx, c in _OFFSETS:
        if dx >= 0:
            d = x[..., dy:, dx:] - x[..., : x.shape[-2] - dy, : x.shape[-1] - dx]
        else:
            d = x[..., dy:, : x.shape[-1] + dx] - x[..., : x.shape[-2] - dy, -dx:]
        tot = tot + c * (delta**2 * (torch.sqrt(1 + (d / delta) ** 2) - 1)).sum()
    return tot


def penalty_grad_curv(x: torch.Tensor, delta: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Gradient of the hyperbolic penalty and its separable-surrogate (Huber) curvature."""
    grad = torch.zeros_like(x)
    curv = torch.zeros_like(x)
    H, W = x.shape[-2:]
    for dy, dx, c in _OFFSETS:
        if dx >= 0:
            a = (..., slice(dy, H), slice(dx, W))
            b = (..., slice(0, H - dy), slice(0, W - dx))
        else:
            a = (..., slice(dy, H), slice(0, W + dx))
            b = (..., slice(0, H - dy), slice(-dx, W))
        d = x[a] - x[b]
        omega = 1.0 / torch.sqrt(1 + (d / delta) ** 2)  # psi'(d)/d, at most 1
        gpair = c * omega * d
        grad[a] += gpair
        grad[b] -= gpair
        curv[a] += 2 * c * omega
        curv[b] += 2 * c * omega
    return grad, curv


def pwls_objective(x_hu, sino, w, i0, g, beta, delta):
    mu = MU_WATER * (1 + x_hu / 1000.0)
    r = project(mu, g) - sino
    return 0.5 * (w / i0 * r**2).sum() + beta * hyperbolic_penalty(x_hu, delta)


@torch.no_grad()
def pwls(sino: torch.Tensor, w: torch.Tensor, i0: float, g: Geometry, beta: float, delta: float = 10.0,
         n_iter: int = 100, x0: torch.Tensor | None = None, history: list | None = None) -> torch.Tensor:
    """PWLS by separable quadratic surrogates with Nesterov momentum and gradient restart.

    SQS denominators (Erdogan & Fessler 1999) make each update a diagonally
    preconditioned gradient step that cannot increase a surrogate of the cost;
    momentum follows Kim, Ramani & Fessler (2015), with the adaptive restart of
    O'Donoghue & Candes (2015). Works on a batch [B,1,V,m]; images are
    independent because the cost and its preconditioner are separable across
    the batch. Initialised from FBP (Hann, cutoff 0.8).
    """
    k = MU_WATER / 1000.0  # d mu / d HU
    wn = w / i0
    if x0 is None:
        x0 = fbp_hu(sino, g, cutoff=0.8)
    ones = torch.ones_like(x0)
    d_data = k * k * backproject(wn * project(ones, g), g)
    x = x0.clone()
    z = x.clone()
    t = 1.0
    for it in range(n_iter):
        mu = MU_WATER * (1 + z / 1000.0)
        r = project(mu, g) - sino
        gd = k * backproject(wn * r, g)
        gp, cp = penalty_grad_curv(z, delta)
        grad = gd + beta * gp
        x_new = z - grad / (d_data + beta * cp + 1e-12)
        if history is not None:
            history.append(float(0.5 * (wn * r**2).sum() + beta * hyperbolic_penalty(z, delta)))
        # gradient-based adaptive restart
        if (grad * (x_new - x)).sum() > 0:
            t = 1.0
            z = x_new.clone()
        else:
            t_new = 0.5 * (1 + math.sqrt(1 + 4 * t * t))
            z = x_new + ((t - 1) / t_new) * (x_new - x)
            t = t_new
        x = x_new
    return x
