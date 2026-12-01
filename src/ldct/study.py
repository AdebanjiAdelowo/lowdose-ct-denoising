"""Train and evaluate a residual denoiser on synthetic conventional CT."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from . import metrics
from .model import ResidualDenoiser
from .phantoms import liver_center, make, qa_abdomen
from .physics import DoseModel, mean_transmission, simulate
from .projector import Geometry
from .recon import fbp_hu, pwls

GEOMETRY = Geometry(n=64, dx=5.6, n_views=90, view_chunk=15)
DOSE_MODEL = DoseModel()
DOSES = (0.50, 0.25, 0.10)
METHODS = ("FBP", "PWLS", "CNN")
BETA_GRID = (0.0, 3e-10, 3e-9, 3e-8, 3e-7, 3e-6, 3e-5, 3e-4)
QA_ANATOMY = 9001


@dataclass(frozen=True)
class Study:
    train_count: int = 96
    validation_count: int = 12
    test_count: int = 24
    epochs: int = 30
    pwls_iterations: int = 12
    qa_repeats: int = 32


@dataclass
class Case:
    seed: int
    truth: np.ndarray
    mask: np.ndarray
    target: torch.Tensor
    sinograms: torch.Tensor
    weights: torch.Tensor
    fbp: torch.Tensor


def simulate_views(transmission, doses, seed):
    pairs = [simulate(transmission, dose, DOSE_MODEL, seed + i) for i, dose in enumerate(doses)]
    sinograms, weights = zip(*pairs)
    return torch.stack(sinograms)[:, None], torch.stack(weights)[:, None]


@torch.no_grad()
def cases(start: int, count: int) -> list[Case]:
    result = []
    for seed in range(start, start + count):
        phantom = make("abdomen", seed, GEOMETRY)
        trans = mean_transmission(phantom.fine, GEOMETRY)
        target = fbp_hu(-trans.log()[None, None], GEOMETRY)[0]
        sino, weights = simulate_views(trans, DOSES, 10 * seed)
        result.append(Case(seed, phantom.truth, phantom.truth > -500, target, sino, weights,
                           fbp_hu(sino, GEOMETRY)))
    return result


def examples(items: list[Case]) -> tuple[torch.Tensor, ...]:
    return (
        torch.cat([item.fbp for item in items]),
        torch.cat([item.target.expand(len(DOSES), -1, -1, -1) for item in items]),
        torch.cat([torch.from_numpy(item.mask)[None, None].expand(len(DOSES), -1, -1, -1)
                   for item in items]),
    )


def masked_l1(prediction, target, mask):
    return ((prediction - target).abs() * mask).sum() / mask.sum() / 100.0


def train(training: list[Case], validation: list[Case], epochs: int):
    model = ResidualDenoiser()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    loader = DataLoader(TensorDataset(*examples(training)), batch_size=12, shuffle=True,
                        generator=torch.Generator().manual_seed(410))
    val_input, val_target, val_mask = examples(validation)
    best = float("inf")
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        for noisy, target, mask in loader:
            optimizer.zero_grad()
            loss = masked_l1(model(noisy), target, mask)
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            score = float(masked_l1(model(val_input), val_target, val_mask)) * 100
        history.append(score)
        if score < best:
            best = score
            best_state = {key: value.clone() for key, value in model.state_dict().items()}
            best_epoch = epoch
    model.load_state_dict(best_state)
    return model, history, best_epoch


@torch.no_grad()
def compare(sino, weights, initial, dose, beta, iterations, model):
    outputs = {method: [] for method in METHODS}
    for s, w, x in zip(sino.split(4), weights.split(4), initial.split(4)):
        outputs["FBP"].append(x[:, 0].numpy())
        outputs["PWLS"].append(pwls(s, w, DOSE_MODEL.i0(dose), GEOMETRY, beta,
                                    n_iter=iterations, x0=x)[:, 0].numpy())
        outputs["CNN"].append(model(x)[:, 0].numpy())
    return {method: np.concatenate(images) for method, images in outputs.items()}


def dose_inputs(items, index):
    return tuple(torch.stack([getattr(item, name)[index] for item in items])
                 for name in ("sinograms", "weights", "fbp"))


def tune_pwls(validation, index, iterations):
    dose = DOSES[index]
    sino, weights, initial = dose_inputs(validation, index)
    scores = []
    for beta in BETA_GRID:
        prediction = torch.cat([
            pwls(s, w, DOSE_MODEL.i0(dose), GEOMETRY, beta, n_iter=iterations, x0=x)
            for s, w, x in zip(sino.split(4), weights.split(4), initial.split(4))
        ])
        scores.append(float(np.mean([
            metrics.rmse(image[0].numpy(), item.truth, item.mask)
            for image, item in zip(prediction, validation)
        ])))
    return BETA_GRID[int(np.argmin(scores))], dict(zip(BETA_GRID, scores))


def qa_data(repeats):
    cx, cy, radius = liver_center(GEOMETRY, QA_ANATOMY)
    lesion = dict(cx=cx, cy=cy, r=8.4, contrast_hu=12.0)
    rod = (cx, cy, 14.0, 80.0)
    assert radius > 5 * GEOMETRY.dx
    baseline = mean_transmission(qa_abdomen(GEOMETRY).fine, GEOMETRY)
    with_rod = mean_transmission(qa_abdomen(GEOMETRY, rods=(rod,)).fine, GEOMETRY)
    absent, present = [], []
    for index in range(repeats):
        options = dict(texture_seed=20000 + index)
        absent.append(mean_transmission(qa_abdomen(GEOMETRY, **options).fine, GEOMETRY))
        present.append(mean_transmission(qa_abdomen(GEOMETRY, lesion=lesion, **options).fine, GEOMETRY))
    return (cx, cy), {"baseline": [baseline] * repeats, "rod": [with_rod] * repeats,
                      "absent": absent, "present": present}


def task_metrics(center, data, dose, beta, iterations, model):
    cx, cy = center
    ix, iy = (round(value / GEOMETRY.dx + (GEOMETRY.n - 1) / 2) for value in center)
    roi = np.s_[:, iy - 4:iy + 5, ix - 4:ix + 5]
    reconstructions = {}
    for group, (name, transmissions) in enumerate(data.items()):
        sino, weights = zip(*(simulate(t, dose, DOSE_MODEL, 40000 + group * 1000 + i)
                              for i, t in enumerate(transmissions)))
        sino = torch.stack(sino)[:, None]
        initial = torch.cat([fbp_hu(batch, GEOMETRY) for batch in sino.split(4)])
        reconstructions[name] = compare(sino, torch.stack(weights)[:, None], initial, dose, beta,
                                        iterations, model)
    channels = metrics.lg_channels(9, GEOMETRY.dx, a_mm=20, n_ch=4)
    result, curves = {}, {}
    for method in METHODS:
        base = reconstructions["baseline"][method]
        samples = base[roi]
        noise = (samples - samples.mean(axis=0)) * np.sqrt(len(samples) / (len(samples) - 1))
        nps = metrics.nps_summary(noise, GEOMETRY.dx)
        diff = reconstructions["rod"][method].mean(axis=0) - base.mean(axis=0)
        f, ttf, f50 = metrics.ttf_from_rod(diff, GEOMETRY.dx, cx, cy, r_max=32.0, bin_mm=2.8)
        dprime = metrics.cho_dprime(reconstructions["present"][method][roi],
                                    reconstructions["absent"][method][roi], channels, paired=True)
        result[method] = dict(noise_sd_hu=nps["noise_sd"], ttf50_per_mm=f50, cho_dprime=dprime)
        curves[method] = dict(nps_frequency=nps["freq"].tolist(), nps=nps["nps"].tolist(),
                              ttf_frequency=f.tolist(), ttf=ttf.tolist())
    return result, curves


def make_figures(output, results, worked_case, curves):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, grid = plt.subplots(2, 4, figsize=(10, 5), layout="constrained")
    truth, predictions = worked_case
    images = {"Phantom": truth, **predictions}
    for (name, image), top, bottom in zip(images.items(), grid[0], grid[1]):
        display = top.imshow(image, cmap="gray", vmin=-160, vmax=240)
        top.set_title(name)
        error = bottom.imshow(image - truth, cmap="RdBu_r", vmin=-100, vmax=100)
        top.axis("off")
        bottom.axis("off")
    fig.colorbar(display, ax=list(grid[0]), label="HU", shrink=0.85)
    fig.colorbar(error, ax=list(grid[1]), label="Error (HU)", shrink=0.85)
    fig.suptitle("Held-out abdomen at 10% incident fluence")
    fig.savefig(output / "reconstructions.png", dpi=150)
    plt.close(fig)

    fig, grid = plt.subplots(2, 2, figsize=(9, 6), layout="constrained")
    for method in METHODS:
        doses = [100 * dose for dose in DOSES]
        grid[0, 0].plot(doses, [results[str(d)][method]["rmse_hu"] for d in DOSES], "o-", label=method)
        grid[0, 1].plot(doses, [results[str(d)][method]["cho_dprime"] for d in DOSES], "o-", label=method)
        grid[1, 0].plot(curves[method]["nps_frequency"], curves[method]["nps"], label=method)
        grid[1, 1].plot(curves[method]["ttf_frequency"], curves[method]["ttf"], label=method)
    grid[0, 0].set(xlabel="Incident fluence (% of reference)", ylabel="Windowed RMSE (HU)")
    grid[0, 1].set(xlabel="Incident fluence (% of reference)", ylabel="CHO d′")
    grid[1, 0].set(xlabel="Spatial frequency (1/mm)", ylabel="Radial NPS (HU² mm²)", title="10% fluence")
    grid[1, 1].set(xlabel="Spatial frequency (1/mm)", ylabel="Relative TTF",
                   title="10% fluence", xlim=(0, 0.5 / GEOMETRY.dx))
    grid[1, 1].axhline(0.5, color="0.6", linewidth=1)
    grid[0, 0].legend()
    fig.savefig(output / "image_quality.png", dpi=150)
    plt.close(fig)


def run(output: Path, config: Study):
    torch.manual_seed(127)
    torch.set_num_threads(4)
    output.mkdir(parents=True, exist_ok=True)
    training = cases(1000, config.train_count)
    validation = cases(2000, config.validation_count)
    test = cases(3000, config.test_count)
    print("Training residual CNN", flush=True)
    model, history, best_epoch = train(training, validation, config.epochs)
    print(f"Selected epoch {best_epoch}, validation MAE {history[best_epoch - 1]:.2f} HU", flush=True)
    center, data = qa_data(config.qa_repeats)
    rows, tuning, scores, all_curves = [], {}, {}, {}
    for index, dose in enumerate(DOSES):
        beta, tuning[str(dose)] = tune_pwls(validation, index, config.pwls_iterations)
        print(f"Evaluating {dose:.0%} fluence, PWLS beta={beta:g}", flush=True)
        predictions = compare(*dose_inputs(test, index), dose, beta, config.pwls_iterations, model)
        tasks, all_curves[str(dose)] = task_metrics(center, data, dose, beta, config.pwls_iterations, model)
        for method, images in predictions.items():
            for item, image in zip(test, images):
                rows.append(dict(dose=dose, method=method, seed=item.seed,
                                 rmse_hu=metrics.rmse(image, item.truth, item.mask),
                                 ssim=metrics.ssim(image, item.truth, item.mask)))
        scores[str(dose)] = {
            method: dict(
                **{key: float(np.mean([row[key] for row in rows
                                       if row["dose"] == dose and row["method"] == method]))
                   for key in ("rmse_hu", "ssim")},
                **tasks[method],
            ) for method in METHODS
        }
        if index == len(DOSES) - 1:
            worked_case = (test[0].truth, {m: images[0] for m, images in predictions.items()})
    record = dict(config=asdict(config), geometry=asdict(GEOMETRY), dose_model=asdict(DOSE_MODEL),
                  torch_version=str(torch.__version__), numpy_version=np.__version__,
                  best_epoch=best_epoch, validation_mae_hu=history,
                  validation_pwls_rmse_hu=tuning, results=scores, test_cases=rows, curves=all_curves)
    (output / "metrics.json").write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    torch.save(model.state_dict(), output / "denoiser.pt")
    make_figures(output, scores, worked_case, all_curves[str(DOSES[-1])])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results"))
    args = parser.parse_args()
    run(args.output, Study())


if __name__ == "__main__":
    main()
