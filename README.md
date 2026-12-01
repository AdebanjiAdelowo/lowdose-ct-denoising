# Low-dose CT reconstruction and denoising

How does a residual CNN change image fidelity, noise, spatial resolution, and low-contrast detectability at reduced simulated CT dose? This study compares filtered backprojection (FBP), penalized weighted least squares (PWLS), and CNN denoising of FBP using identical noisy sinograms for all three methods.

## Experiment

- **Acquisition.** Synthetic abdominal phantoms are projected at twice the reconstruction sampling density. The model averages transmission across detector sub-bins and adds Poisson photon noise and Gaussian electronic noise before taking the negative logarithm. Reconstruction uses 90 parallel-beam views on a 64 × 64 grid with 5.6 mm pixels. Incident fluence is 50%, 25%, or 10% of a reference 200,000 photons per bin and view.
- **Reconstruction.** FBP uses a Hann-windowed ramp filter. PWLS starts from the same FBP image, uses count-derived statistical weights and an edge-preserving hyperbolic penalty, and runs for 12 iterations. The regularization strength is selected separately at each fluence by minimizing validation RMSE over eight candidates.
- **Learning.** A five-layer residual CNN maps noisy FBP to noiseless FBP. Adam minimizes masked L1 loss over 30 epochs, with the checkpoint selected by validation MAE. Training, validation, and testing use 96, 12, and 24 distinct anatomy seeds, respectively. All three fluence levels are represented in training.
- **Image quality.** Mean RMSE and SSIM are computed on the held-out anatomy against the block-averaged phantom in the abdominal soft-tissue window (−160 to 240 HU). Pixels with ground truth above −500 HU form the evaluation mask.
- **Task measurements.** Noise power spectra use 32 repeats of a fixed liver background in a 9 × 9 ROI. The task transfer function (TTF) is estimated from the radial edge response to an 80 HU, 14 mm radius insert. A four-channel Laguerre–Gauss Hotelling observer assesses detection of a 12 HU, 8.4 mm radius lesion. The observer fits its template on 16 matched background pairs and evaluates on 16 separate pairs, each containing independently simulated signal-present and signal-absent measurements.

## Results

| Fluence | Method | RMSE (HU) | SSIM | Liver noise SD (HU) | TTF50 (mm⁻¹) | CHO d′ |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: |
| 50% | FBP | 40.55 | 0.691 | 8.02 | 0.0432 | 0.97 |
| 50% | PWLS | 38.98 | 0.713 | 10.20 | 0.0473 | 1.06 |
| 50% | CNN | 40.64 | 0.691 | 2.26 | 0.0431 | 1.44 |
| 25% | FBP | 41.08 | 0.673 | 11.66 | 0.0448 | 0.34 |
| 25% | PWLS | 39.34 | 0.716 | 5.14 | 0.0463 | 0.15 |
| 25% | CNN | 40.85 | 0.685 | 3.34 | 0.0420 | -0.08 |
| 10% | FBP | 42.56 | 0.634 | 20.44 | 0.0458 | 1.14 |
| 10% | PWLS | 40.68 | 0.676 | 11.28 | 0.0461 | 1.19 |
| 10% | CNN | 41.33 | 0.671 | 6.27 | 0.0420 | 0.90 |

Validation selected PWLS penalty weights of 3e-09, 3e-08, 3e-08 at 50%, 25%, and 10% fluence, respectively. A zero weight reduces the objective to weighted least squares.

At 10% fluence, the CNN reduced liver noise from 20.44 to 6.27 HU relative to FBP and reduced windowed RMSE from 42.56 to 41.33 HU. TTF50 fell from 0.0458 to 0.0420 mm⁻¹. The CNN's observer d′ exceeded FBP at 50% fluence and fell below it at 25% and 10%. PWLS achieved the lowest RMSE at all three fluence levels. The observer point estimates describe the fixed liver task and are sensitive to the small observer sample.

Across 24 held-out anatomies at 10% fluence, the paired mean CNN-minus-FBP RMSE difference was −1.24 HU (95% percentile bootstrap interval −1.48 to −1.01 HU). The corresponding PWLS-minus-FBP difference was −1.88 HU (−2.61 to −1.18 HU). These intervals use 10,000 resamples of the paired anatomy-level differences and condition on the trained model and simulation settings.

![Held-out reconstructions and HU errors at 10% fluence](results/reconstructions.png)

[Image-quality plots](results/image_quality.png) · [Per-case metrics and spectral curves](results/metrics.json) · [Trained CNN weights](results/denoiser.pt)

## Reproduce the study

Use Python 3.11 and [uv](https://docs.astral.sh/uv/).

```sh
uv sync --locked --no-editable
uv run --locked --no-editable python -m pytest -q
uv run --locked --no-editable python -m ldct.study --output results
```

The study runs on CPU and generates its phantoms locally. Reproduction regenerates the linked local artifacts under the Git-ignored output directory. It writes the selected model weights, a JSON record of per-case metrics and spectral curves, and two figures. The `src/ldct/` package contains the physics, projector, phantom, reconstruction, metric, and learning code. `tests/` covers adjointness, water HU recovery, PWLS objective descent, noise scaling, task metrics, and the CNN training step.

## Scope

The model represents monoenergetic 2D parallel-beam CT. The fluence percentages refer to the simulation and do not estimate patient dose. The fixed liver task, coarse sampling, and small observer evaluation set limit how broadly the task measurements can be interpreted. The CNN's noiseless FBP targets inherit the spatial response of the FBP filter. Clinical, spectral, and photon-counting acquisitions require separate data and evaluation.
