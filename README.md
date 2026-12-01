# fly_exo

Fly-olfactory (mushroom-body / Fly Bloom Filter) novelty detection for exoplanet transmission spectra.
Detects spectra containing an unmodelled absorber against a library of normal petitRADTRANS spectra, benchmarked
against PCA residual, nearest neighbour, random forest and MLP baselines, on raw 256-bin spectra and 32-d autoencoder latents.

Start with `reports/fly_project_report.md` and `reports/report_ae_latent_fly.md`.

Input spectra (`binned_prt_spec.npy`, `binned_anomalous_spec.npy`, parameters, wavelengths) are not included.

## Contents

### `reports/` — Markdown write-ups

- `reports/fly_project_report.md` (32 kB, 2026-11-13)
- `reports/report_ae_latent_fly.md` (14 kB, 2026-11-16)

### `scripts/` — Analysis and Modal GPU job scripts

- `scripts/fly_gpu.py` (3 kB, 2026-11-12)
- `scripts/fly_gpu_r2.py` (3 kB, 2026-11-12)
- `scripts/bench_torch.py` (3 kB, 2026-11-12)
- `scripts/bench_rf.py` (1 kB, 2026-11-12)
- `scripts/bench_fly_trained.py` (4 kB, 2026-11-12)
- `scripts/ae_fly.py` (4 kB, 2026-11-16)
- `scripts/ae_fly_trained.py` (4 kB, 2026-11-16)
- `scripts/kc_sweep_latent.py` (5 kB, 2026-11-18)
- `scripts/apl_sweep.py` (5 kB, 2026-11-18)
- `scripts/kc_sweep2.py` (5 kB, 2026-11-18)
- `scripts/kc_sweep_job1.sh` (0 kB, 2026-11-18)
- `scripts/kc_sweep_job2.sh` (0 kB, 2026-11-18)

### `results/` — Result tables (per-seed and summary metrics)

- `results/method_summary.csv` (0 kB, 2026-11-12)
- `results/auc_by_abundance_test.csv` (1 kB, 2026-11-12)
- `results/fly_grid_auc.csv` (60 kB, 2026-11-12)
- `results/benchmark_summary.csv` (2 kB, 2026-11-12)
- `results/benchmark_per_seed.csv` (2 kB, 2026-11-12)
- `results/benchmark_summary_with_trained_fly.csv` (3 kB, 2026-11-12)
- `results/benchmark_per_seed_with_trained_fly.csv` (3 kB, 2026-11-12)
- `results/ae_fly_summary.csv` (1 kB, 2026-11-16)
- `results/ae_fly_per_seed.csv` (2 kB, 2026-11-16)
- `results/fly_variants_spectrum_vs_latent_summary.csv` (1 kB, 2026-11-16)
- `results/fly_variants_spectrum_vs_latent_per_seed.csv` (4 kB, 2026-11-16)
- `results/kc_sweep_latent_summary.csv` (5 kB, 2026-11-18)
- `results/kc_sweep_latent_per_seed.csv` (18 kB, 2026-11-18)
- `results/apl_sweep_summary.csv` (7 kB, 2026-11-18)
- `results/apl_sweep_per_seed.csv` (23 kB, 2026-11-18)
- `results/kc_sweep_full_summary.csv` (9 kB, 2026-11-18)
- `results/kc_sweep_full_per_seed.csv` (31 kB, 2026-11-18)

### `figures/` — Figures and slide-deck plots

- `figures/fly_anomaly_results.png` (157 kB, 2026-11-12)
- `figures/fly_architecture.png` (447 kB, 2026-11-12)
- `figures/fly_architecture.svg` (115 kB, 2026-11-12)
- `figures/benchmark_fly_mlp_rf.png` (152 kB, 2026-11-12)
- `figures/benchmark_fly_trained.png` (183 kB, 2026-11-12)
- `figures/fly_trained_architecture.png` (464 kB, 2026-11-12)
- `figures/fly_trained_architecture.svg` (78 kB, 2026-11-12)
- `figures/pca_variance_normalized.png` (116 kB, 2026-11-12)
- `figures/slide1_anomaly_signal.png` (320 kB, 2026-11-12)
- `figures/slide2_fly_score_distributions.png` (184 kB, 2026-11-12)
- `figures/slide3_overall_auc.png` (121 kB, 2026-11-12)
- `figures/slide4_auc_vs_abundance.png` (235 kB, 2026-11-12)
- `figures/slide5_detection_at_fixed_fpr.png` (122 kB, 2026-11-12)
- `figures/slide6_fly_kc_scaling.png` (201 kB, 2026-11-12)
- `figures/ae_latent_fly.png` (167 kB, 2026-11-16)
- `figures/ae_latent_fly_trained.png` (173 kB, 2026-11-16)
- `figures/kc_sweep_latent.png` (218 kB, 2026-11-18)
- `figures/apl_sweep.png` (266 kB, 2026-11-18)
- `figures/kc_sweep_full.png` (246 kB, 2026-11-18)

### `data/` — Per-spectrum score arrays (.npz) from GPU jobs

- `data/scores_aefly.npz` (7890 kB, 2026-11-16)
- `data/scores_aeflytrained.npz` (446 kB, 2026-11-16)
- `data/scores_kcsweep.npz` (4508 kB, 2026-11-18)
- `data/scores_apl_spectrum.npz` (3551 kB, 2026-11-18)
- `data/scores_apl_latent.npz` (3621 kB, 2026-11-18)
- `data/scores_kc_part1_spectrum_fly250k.npz` (196 kB, 2026-11-18)
- `data/scores_kc_part1_latent250k.npz` (650 kB, 2026-11-18)
- `data/scores_kc_part1_spectrum_trained.npz` (3095 kB, 2026-11-18)
- `data/scores_kc_part2_spectrum_trained250k.npz` (442 kB, 2026-11-18)

### `other/` — Trained autoencoder models (tar.gz)

- `other/ae_models.tar.gz` (6686 kB, 2026-11-16)
