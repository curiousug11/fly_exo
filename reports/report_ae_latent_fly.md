# Autoencoder latent as input to the fly circuit

**Question.** Does compressing each transmission spectrum into a 32-d autoencoder (AE) latent, learned from normal spectra only, give the fly olfactory circuit a better input than the 256-bin spectrum itself?

**Answer.** No. With the AE latent as input, all three fly variants score lower on the fixed benchmark test set. The untrained fly drops from 0.751 to 0.715 test AUC, the trained-readout fly from 0.815 to 0.767, and the fully trained fly from 0.832 to 0.771. In the same run, the AE's own reconstruction error proved the strongest detector in the project so far: 0.865 ± 0.001 test AUC without using any anomaly labels.

---

## 1. Data and protocol

The data and protocol are unchanged from the earlier fly / MLP / RF benchmark.

- **Spectra.** Binned pRT transit depths, 256 bins over 0.615–7.92 µm. pRT rows 0–999 are the parameter twins of the anomalies and are excluded from every split.
- **Splits (seed 0).**
  - Normal training set: 78,180 spectra.
  - Validation normals: 9,772 spectra, used only to monitor the AE and to set detection thresholds.
  - Test normals: 9,773 spectra.
  - Anomalies: 500 spectra used only as supervised training anomalies, and 500 test anomalies that no model ever sees.
- **Anomalies.** Each anomaly adds one new absorber (features near 3.0–3.1 and 3.85–4.1 µm) to an otherwise normal atmosphere. The log abundance log X ranges from −9 to −3.
- **Normalisation.** Each spectrum is z-scored over its own 256 bins, then each channel is standardised with the mean and std of the training normals.
- **Metrics.** All metrics are on the test set (9,773 normals + 500 anomalies), as mean ± sd over 3 seeds.
  - Overall test AUC.
  - AUC within each 1-dex log X bin.
  - Detection rate (TPR) at a 1% (and 5%) false-alarm rate. The threshold is the 99th (95th) percentile of each model's scores on the validation normals, so no anomaly labels are used to set it.

Signal size per test bin, measured as the median peak excess (largest per-bin excess of the anomaly over its normal twin, in ppm):

| log X bin | −9 to −8 | −8 to −7 | −7 to −6 | −6 to −5 | −5 to −4 | −4 to −3 |
|---|---|---|---|---|---|---|
| n test anomalies | 73 | 82 | 100 | 67 | 92 | 86 |
| median peak excess (ppm) | 0.085 | 0.79 | 7.9 | 21 | 36 | 70 |

For comparison, the median transit depth is about 7,900 ppm.

## 2. Methods

### 2.1 Autoencoder

| Item | Setting |
|---|---|
| Architecture | 256 → 512 → 256 → 128 → **32** → 128 → 256 → 512 → 256 (600,096 parameters) |
| Activation | GELU on hidden layers; latent and output layers are linear |
| Loss | MSE on the normalised spectrum |
| Optimiser | AdamW, lr 1e-3, weight decay 1e-4, batch 256 |
| Schedule | Cosine annealing stepped every batch, 1e-3 → 1e-6 over 100 epochs |
| Training data | 78,180 training normals only. No early stopping or model selection. Validation normals were only monitored. |
| Seeds | 3 (seed k sets the AE initialisation and data order) |

All three seeds converged to the same reconstruction error. Final training MSE was 7.2e-5 for every seed, and final validation MSE was 7.98e-5, 7.93e-5 and 7.86e-5 for seeds 0–2. The two errors are close, so the AE does not overfit the normals.

### 2.2 Fly circuit on the latent

The 32-d latent of each spectrum is standardised per channel with the training-normal latent mean and std. It then replaces the 256-bin spectrum as the projection-neuron (PN) input. Every other setting is the benchmark default. Seed k uses AE seed k and fly wiring seed 1000k + 7, the same wiring as the earlier spectrum runs.

| Variant | What is learned | Training |
|---|---|---|
| No labels (untrained) | KC→MBON weights by one unsupervised counting pass over training normals, w_j = (1 − ε)^c_j | Normals only |
| Trained readout | Linear KC→MBON readout. PN→KC wiring is fixed and random; KC code is binary | 78,180 normals + 500 anomalies, weighted BCE, Adam 1e-3, batch 512, 30 epochs |
| Fully trained | PN→KC strengths on the fixed sparsity mask (initialised to 1) plus the readout, trained end-to-end; winning KCs keep graded activations | Same as above |

Shared circuit settings: 50,000 Kenyon cells (KCs), 6 PN inputs per KC, top 5% active (K = 2,500), ε = 0.3.

The AE stays frozen while the fly is trained.

### 2.3 Comparisons

- **AE reconstruction error.** Per-spectrum MSE between input and reconstruction. It is an unsupervised score that came out of the same run.
- **Untrained fly on the 256-bin spectrum.** Re-run inside the same job as a pipeline check. It reproduced the benchmark exactly: 0.751 ± 0.007 overall and identical AUC in every abundance bin.
- **Trained-readout and fully trained flies on the spectrum, supervised MLP, random forest.** Taken from the earlier benchmark run. That run used the same data, splits, wiring seeds and training script, so these numbers were not re-run here.

### 2.4 Compute

Both jobs ran on a Modal NVIDIA A10G with a numpy + torch image. The AE plus untrained fly took 146 s for 3 seeds, and the two trained fly variants took 137 s for 3 seeds. AUCs were computed locally with scikit-learn from the returned score arrays.

## 3. Results

### 3.1 Overall

| Model | Input | Labels | Test AUC | TPR @ 1% FPR | TPR @ 5% FPR |
|---|---|---|---|---|---|
| Fly, no labels | Spectrum (256) | none | 0.751 ± 0.007 | 0.49 | 0.54 |
| Fly, no labels | **AE latent (32)** | none | **0.715 ± 0.013** | **0.36** | **0.41** |
| Fly, trained readout | Spectrum (256) | 500 anomalies | 0.815 ± 0.001 | 0.50 | 0.55 |
| Fly, trained readout | **AE latent (32)** | 500 anomalies | **0.767 ± 0.002** | **0.39** | **0.45** |
| Fly, fully trained | Spectrum (256) | 500 anomalies | 0.832 ± 0.003 | 0.54 | 0.59 |
| Fly, fully trained | **AE latent (32)** | 500 anomalies | **0.771 ± 0.001** | **0.40** | **0.46** |
| AE reconstruction error | Spectrum (256) | none | 0.865 ± 0.001 | 0.68 | 0.71 |
| MLP (256-512-256-1) | Spectrum (256) | 500 anomalies | 0.856 ± 0.009 | 0.60 | 0.64 |
| Random forest | Spectrum (256) | 500 anomalies | 0.803 ± 0.002 | 0.45 | 0.51 |

Achieved test false-alarm rates at the nominal 1% threshold ranged from 0.9% to 1.1% for all of these models except the random forest (about 0.7%).

![Fly variants on the 256-bin spectrum vs on the 32-d AE latent](https://claude.ai/api/artifacts/e662046f-07ef-463e-9ac6-49b9af31957f)

*Figure 1. (a) Test AUC for each fly variant with spectrum input (filled circles) and AE-latent input (open squares). Points are seeds and bars are means (n = 3). (b) Test AUC per new-species log-abundance bin, averaged over 3 seeds. Solid lines are spectrum input and dashed lines are AE-latent input.*

### 3.2 By abundance

Test AUC per log X bin, mean of 3 seeds:

| Model | Input | −9 to −8 | −8 to −7 | −7 to −6 | −6 to −5 | −5 to −4 | −4 to −3 |
|---|---|---|---|---|---|---|---|
| Fly, no labels | Spectrum | 0.49 | 0.50 | 0.64 | 0.88 | 0.97 | 1.00 |
| Fly, no labels | AE latent | 0.49 | 0.50 | 0.60 | 0.83 | 0.89 | 0.98 |
| Fly, trained readout | Spectrum | 0.48 | 0.63 | 0.80 | 0.95 | 0.99 | 1.00 |
| Fly, trained readout | AE latent | 0.49 | 0.58 | 0.69 | 0.90 | 0.94 | 0.99 |
| Fly, fully trained | Spectrum | 0.50 | 0.68 | 0.83 | 0.96 | 0.99 | 1.00 |
| Fly, fully trained | AE latent | 0.49 | 0.61 | 0.70 | 0.88 | 0.93 | 1.00 |
| AE reconstruction error | Spectrum | 0.55 | 0.70 | 0.90 | 0.99 | 1.00 | 1.00 |
| MLP | Spectrum | 0.51 | 0.73 | 0.89 | 0.97 | 1.00 | 1.00 |

![Untrained fly on spectrum vs AE latent, and AE reconstruction error](https://claude.ai/api/artifacts/f565b58f-ba28-4ea0-a25e-61cab3c9b955)

*Figure 2. (a) Test AUC per seed and mean (n = 3) for the untrained fly on the spectrum, the untrained fly on the AE latent, and the AE reconstruction error. (b) The same three detectors by log-abundance bin. Thin lines are individual seeds.*

### 3.3 Observations

1. **The latent lowers every fly variant, and the trained variants lose the most.** Overall AUC drops by 0.036 for the untrained fly, 0.048 for the trained readout and 0.061 for the fully trained fly. Detection at 1% false alarms falls by 0.11–0.14 in every case.
2. **The losses sit at intermediate abundance.** The largest drops are at log X −7 to −6 (about 8 ppm median excess), where AUC falls by 0.05–0.13. At −6 to −4 the drop is 0.05–0.07. Below −8 (≲ 0.1 ppm) every fly variant is at chance with either input. At −4 to −3 all variants stay at 0.98–1.00.
3. **Learning the PN→KC wiring no longer helps on the latent.** On the spectrum, the fully trained fly beats the trained readout by +0.017 AUC. On the latent the gain is +0.004. With 32 inputs and 6 per KC, there is little left to re-weight.
4. **Supervision still helps on the latent, but recovers less.** Trained readout minus untrained fly is +0.052 on the latent versus +0.064 on the spectrum.
5. **The AE reconstruction error is the best detector in the project so far.** It needs no anomaly labels, yet beats the supervised MLP overall (0.865 vs 0.856) and at 1% false alarms (TPR 0.68 vs 0.60). It is the only model above chance in the −9 to −8 bin (0.55), and it matches the MLP at −8 to −7 (0.70 vs 0.73). Its seed-to-seed spread is also small (sd 0.001).

## 4. Interpretation

The AE is trained to reconstruct normal spectra through a 32-d bottleneck. A weak new-absorber feature is not part of what it learned to encode. That feature is therefore either mapped onto a normal-looking latent code or left in the part of the spectrum the bottleneck discards. In both cases the signal ends up in the **reconstruction residual**, not the latent. Any detector that reads only the latent, the fly included, loses that signal, and labels cannot recover it. The reconstruction error measures the residual directly, which is why it performs so well.

This matches the earlier PCA result, where the residual off the normal linear subspace was the strongest unsupervised baseline. The interpretation is a hypothesis: no test here measures directly where the anomaly signal goes. A direct check would compare the distance of anomaly latents from the normal latent distribution with the size of their residuals.

## 5. Caveats

- **Noiseless spectra.** All AUCs are upper bounds. Reconstruction-error detectors may be especially sensitive to adding noise. On normal spectra the reconstruction MSE is about 8e-5 in standardised units, an RMS of about 0.009 σ per channel, so even modest noise would swamp the residual. This has not been tested.
- **Fixed AE hyperparameters.** The architecture, latent size, learning rate, weight decay and epoch count were set in advance and not tuned. A different latent size or a regularised or variational AE might change how much anomaly information the latent keeps. Only latent size 32 was tested.
- **Supervised fly variants are not converged.** Training losses were still falling at epoch 30 (trained readout: 0.92–0.93 at epoch 10 → 0.67–0.68 at epoch 30; fully trained: 0.85–0.86 → 0.64–0.65). Their AUCs are lower bounds under this protocol, as they were for the spectrum versions.
- **Not like-for-like across label use.** The supervised models learn this particular absorber's signature. The unsupervised detectors, including the AE reconstruction error, are general novelty detectors.
- **Three seeds.** The ± values are sample standard deviations over 3 seeds and give only a rough measure of variability.

## 6. Suggested next steps

1. Feed the fly the 256-d reconstruction residual instead of the latent, or the residual concatenated with the latent.
2. Sweep the latent size (e.g. 8, 16, 32, 64, 128) to see how both the reconstruction error and the latent-input fly change with bottleneck width.
3. Test robustness by adding realistic per-bin noise to both normal and anomalous spectra.
4. Run the direct diagnostic from §4: latent-space distance vs residual norm for each test anomaly.

## 7. Files

| File | Contents |
|---|---|
| [ae_fly.py](https://claude.ai/api/artifacts/62148a60-158c-42c9-b967-31c1e78d019b) | Modal script: AE training, AE reconstruction error, untrained fly on latent and on spectrum |
| [ae_fly_trained.py](https://claude.ai/api/artifacts/29949087-7503-4842-81de-b90d0b4af0d5) | Modal script: trained-readout and fully trained fly on frozen AE latents |
| [ae_models.tar.gz](https://claude.ai/api/artifacts/c6e66967-aa5d-4d2b-8f32-2187112e955b) | Trained AE weights, one file per seed (ae_seed0–2.pt) |
| [scores_aefly.npz](https://claude.ai/api/artifacts/5683e627-9acf-4437-8797-b6ff08552315) | Per-spectrum scores, AE loss curves, and 32-d latents for the validation, test and anomaly sets (training-normal latents not stored) |
| [scores_aeflytrained.npz](https://claude.ai/api/artifacts/d036608e-281c-45ca-9643-2380c89709bf) | Per-spectrum logits and loss curves for the trained fly variants on the latent |
| [ae_fly_summary.csv](https://claude.ai/api/artifacts/c60d3d1f-9147-4d93-b5bd-16eef7706f1f) | Summary metrics: untrained fly on latent and on spectrum, AE reconstruction error |
| [fly_variants_spectrum_vs_latent_summary.csv](https://claude.ai/api/artifacts/ed6eac5a-1b4c-47b4-996a-e3af15bfbda5) | Summary metrics for all six fly configurations |
| [fly_variants_spectrum_vs_latent_per_seed.csv](https://claude.ai/api/artifacts/d29b6d95-732e-406b-bba1-454855334756) | Per-seed metrics for all six fly configurations |
| [benchmark_summary_with_trained_fly.csv](https://claude.ai/api/artifacts/82cab05e-b627-4634-8ac5-334ad0235fb5) | Earlier benchmark (spectrum input): fly variants, MLP, random forest |
