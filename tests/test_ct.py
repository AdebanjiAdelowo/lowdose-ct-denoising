import numpy as np
import torch

from ldct.metrics import cho_dprime, nps_2d, ttf_from_rod
from ldct.model import ResidualDenoiser
from ldct.physics import DoseModel, hu_to_mu, simulate
from ldct.projector import Geometry, backproject, project
from ldct.recon import fbp_hu, pwls, pwls_objective

torch.set_num_threads(2)


def test_projector_adjoint_and_gradient():
    g = Geometry(n=20, dx=2.0, n_views=27, view_chunk=9)
    rng = torch.Generator().manual_seed(7)
    image = torch.randn(2, 1, g.n, g.n, generator=rng, dtype=torch.float64, requires_grad=True)
    sino = torch.randn(2, 1, g.n_views, g.m, generator=rng, dtype=torch.float64)
    lhs = (project(image, g) * sino).sum()
    adjoint = backproject(sino, g)
    torch.testing.assert_close(lhs, (image * adjoint).sum(), atol=1e-10, rtol=1e-10)
    lhs.backward()
    torch.testing.assert_close(image.grad, adjoint)


def test_water_insert_and_pwls_objective():
    g = Geometry(n=32, dx=2.0, n_views=60, view_chunk=15)
    c = torch.arange(g.n) - (g.n - 1) / 2
    radius = torch.hypot(c[:, None], c)
    truth = torch.where(radius < 10, 0.0, -1000.0)[None, None]
    sino = project(hu_to_mu(truth), g)
    initial = fbp_hu(sino, g)
    assert abs(float(initial[0, 0][radius < 5].mean())) < 40
    weights = torch.full_like(sino, 1e5)
    beta = 3e-7
    prediction = pwls(sino, weights, 1e5, g, beta, n_iter=8, x0=initial)
    assert pwls_objective(prediction, sino, weights, 1e5, g, beta, 10.0) < pwls_objective(
        initial, sino, weights, 1e5, g, beta, 10.0
    )


def test_dose_and_nps():
    model = DoseModel()
    trans = torch.full((128, 128), 0.25)
    low, _ = simulate(trans, 0.10, model, 13)
    high, _ = simulate(trans, 0.50, model, 13)
    torch.testing.assert_close(low, simulate(trans, 0.10, model, 13)[0])
    assert 4.5 < float(low.var() / high.var()) < 5.5
    noise = low.numpy().reshape(-1, 16, 16)
    nps = nps_2d(noise, 2.0)
    np.testing.assert_allclose(nps.sum() / 32**2, noise.var(axis=(1, 2)).mean(), rtol=1e-6)


def test_task_metrics_resolve_known_signal():
    from scipy.special import erfc

    c = (np.arange(128) - 63.5) * 0.5
    radius = np.hypot(c[:, None], c)
    image = erfc((radius - 10) / np.sqrt(2))
    _, _, f50 = ttf_from_rod(image, 0.5, 0, 0, r_max=20, bin_mm=0.25)
    np.testing.assert_allclose(f50, np.sqrt(np.log(2) / 2) / np.pi, rtol=0.08)

    rng = np.random.default_rng(42)
    absent = rng.normal(size=(200, 3, 3))
    present = rng.normal(size=(200, 3, 3))
    present[:, 1, 1] += 2
    channels = np.eye(9)[[4, 5]]
    assert 1.5 < cho_dprime(present, absent, channels, paired=True) < 2.5


def test_cnn_identity_initialization_and_training_step():
    image = torch.randn(2, 1, 16, 16) * 100
    model = ResidualDenoiser()
    torch.testing.assert_close(model(image), image)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    model(image).sub(image + 10).abs().mean().backward()
    optimizer.step()
    assert not torch.equal(model(image), image)
