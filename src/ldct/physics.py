"""Monoenergetic transmission CT data model with quantum and electronic noise.

Line integrals are computed on a phantom grid finer than the reconstruction
grid; transmissions (not line integrals) are averaged over the fine detector
sub-bins, which models the nonlinear partial-volume effect at edges.
Measured counts are

    y = Poisson(I0 * T) + N(0, sigma_e^2),

and the post-log sinogram is p = -log(max(y, eps) / I0). Dose is
proportional to I0. The model is monoenergetic (no beam hardening or scatter)
and parallel-beam; it does not describe any specific scanner.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from .projector import Geometry, project

MU_WATER = 0.0193  # 1/mm, water at about 70 keV (NIST XCOM: 0.193 cm^2/g)


def hu_to_mu(hu):
    return MU_WATER * (1.0 + hu / 1000.0)


def mu_to_hu(mu):
    return (mu / MU_WATER - 1.0) * 1000.0


@dataclass(frozen=True)
class DoseModel:
    i0_full: float = 2.0e5  # incident photons per detector bin and view at 100% dose
    sigma_e: float = 5.0  # electronic noise std (photon-count units)
    eps: float = 0.5  # clamp before the log

    def i0(self, dose: float) -> float:
        return self.i0_full * dose


def mean_transmission(fine_hu: np.ndarray, g: Geometry, factor: int = 2) -> torch.Tensor:
    """Noise-free mean transmission on the reconstruction detector, shape [V, m]."""
    gf = g.fine(factor)
    mu = torch.from_numpy(hu_to_mu(np.clip(fine_hu.astype(np.float64), -1000, None))).float()
    with torch.no_grad():
        li = project(mu[None, None], gf)[0, 0].double()
    t = torch.exp(-li).reshape(g.n_views, g.m, factor).mean(-1)
    return t.float()


def noisy_counts(trans: torch.Tensor, i0: float, sigma_e: float, gen: torch.Generator) -> torch.Tensor:
    lam = (trans.double() * i0)
    y = torch.poisson(lam, generator=gen)
    if sigma_e > 0:
        y = y + sigma_e * torch.randn(lam.shape, generator=gen, dtype=lam.dtype)
    return y.float()


def post_log(y: torch.Tensor, i0: float, eps: float = 0.5) -> torch.Tensor:
    return -torch.log(torch.clamp(y, min=eps) / i0)


def stat_weights(y: torch.Tensor, sigma_e: float, eps: float = 0.5) -> torch.Tensor:
    """Inverse-variance weights for post-log data: Var(p) ~ (y + sigma_e^2) / y^2."""
    yc = torch.clamp(y, min=eps)
    return yc**2 / (yc + sigma_e**2)


def simulate(trans: torch.Tensor, dose: float, dm: DoseModel, seed: int):
    """Return (post-log sinogram, weights) as [V, m] tensors for one noise realisation."""
    gen = torch.Generator().manual_seed(int(seed))
    i0 = dm.i0(dose)
    y = noisy_counts(trans, i0, dm.sigma_e, gen)
    return post_log(y, i0, dm.eps), stat_weights(y, dm.sigma_e, dm.eps)
