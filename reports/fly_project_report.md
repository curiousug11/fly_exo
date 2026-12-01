# Fruit-fly olfactory circuit for detecting an unseen absorber in exoplanet transmission spectra

**Project report.** Work done 12 Nov 2026 in three sessions (main analysis, slide figures, PCA variance figure); audited and compiled 13 Nov 2026.

---

## Summary

A model of the *Drosophila* mushroom-body circuit, the Fly Bloom Filter (FBF) of Dasgupta et al. (2018, PNAS 115:13093), was built as a novelty detector for binned petitRADTRANS (pRT) transmission spectra. Its task was to flag spectra that contain an extra absorbing species absent from the training set.

| Model | Labels used | Test ROC AUC (3 seeds) | Detection at 1% false alarms | at 5% |
|---|---|---|---|---|
| Fly, untrained (count-based readout, 50k KCs) | none | 0.751 ± 0.007 | 0.49 | 0.54 |
| Fly, trained readout only | 500 anomalies | 0.815 ± 0.001 | 0.50 | 0.55 |
| Fly, fully trained | 500 anomalies | 0.832 ± 0.003 | 0.54 | 0.59 |
| Random forest (cuML, 300 trees) | 500 anomalies | 0.803 ± 0.002 | 0.45 | 0.51 |
| MLP 256-512-256-1 | 500 anomalies | 0.856 ± 0.009 | 0.60 | 0.64 |

Main findings:

1. Without labels, the fly circuit reaches AUC 0.75–0.76. Under the earlier protocol, which tuned on validation anomalies, it beat nearest-neighbour distance (0.741) but lost to a PCA reconstruction residual (0.847).
2. About a third of anomalies (33%) change the spectrum by less than 1 ppm. In the lowest-abundance bin (log X −9 to −8, median 0.085 ppm) every model is at chance, so no method can approach AUC 1.
3. All the differences between models sit in the weak-signal range, roughly 1–20 ppm (log X −8 to −6). Above log X −5 every model is near-perfect.
4. Training only the KC→MBON readout of the fly circuit, on its fixed random 50k-cell code, already beats the random forest in AUC. Learning the input weights as well adds about 0.02, and the MLP is still about 0.02 higher.
5. The AUC gains from supervision barely show up at a strict 1% false-alarm rate (fly 0.49 → 0.50 with a trained readout).

---

## 1. Data and the anomaly definition

**What.** Characterised the dataset in `/Users/gshukla/Downloads/dev/Autoencoder/data/anomaly/binned` and the signal that defines an anomaly.

**Why.** The physical size of the anomaly signal sets an upper limit on what any detector can achieve. That limit has to be known before results are interpreted.

**How.**
- `binned_prt_spec.npy`: 98,725 normal pRT transit-depth spectra × 256 wavelength bins (0.615–7.92 µm, ascending), with parameters in `prt_params_clean.npy` (98,725 × 9).
- `binned_anomalous_spec.npy`: 1,000 anomalous spectra, with parameters in `anomalous_params.npy` (1,000 × 10).
- Each parameter column was compared numerically. Columns 0–8 of the anomalous parameters equal `prt_params_clean` rows 0–999 exactly, and column 9 is the log abundance of a new species, from −9 to −3. Each anomaly therefore has a normal "twin": the same atmosphere without the new species.
- Peak excess was defined as the maximum over the 256 bins of (anomalous − twin), in ppm. The wavelengths of the strongest median log-ratio identify the absorption bands.

**Result.**
- The new species absorbs at about 3.0–3.1 µm and 3.85–4.1 µm.
- Across all 1,000 anomalies, the median peak excess is 6.7 ppm, against a median transit depth of about 7,740 ppm. The 5th / 50th / 95th percentiles are 0.007 / 6.7 / 930 ppm, and 33% of anomalies are below 1 ppm.
- Peak excess is not a clean function of abundance. At fixed log X it varies by orders of magnitude with the other atmospheric parameters: one anomaly at log X ≈ −3.0 peaks at 7 ppm, while one at −3.5 peaks at 2,300 ppm.
- The spectra are noiseless, so every AUC in this report is an upper bound relative to realistic observations.

![Slide 1 — a typical anomaly against its normal twin, and peak excess for all 1,000 anomalies]({{artifact:24afa65e-d1c0-41ba-9b44-92fb0727ffc7}})

---

## 2. Data splits and removal of the parameter twins

**What.** Built fixed train / validation / test splits.

**Why.** The twins (prt rows 0–999) differ from the anomalies only by the new species. Leaving them in training or test would let a model memorise near-identical atmospheres. As the user instructed, they were removed from every split.

**How.**
- Normals: `X = binned_prt_spec[1000:]` (97,725 spectra). The permutation `rng = np.random.default_rng(0); idx = rng.permutation(len(X))` was split 80 / 10 / 10.
- Anomalies: the same `rng` then drew `aidx = rng.permutation(1000)`, giving `aidx[:500]` and `aidx[500:]`.

**Result.**
- Normals: 78,180 train / 9,772 val / 9,773 test.
- Anomalies: 500 + 500. In the original protocol the first 500 were validation anomalies; in the benchmark they became the supervised training anomalies. The second 500 are always the test anomalies.
- Every model in the project was scored on the same test set: 9,773 normals plus the same 500 anomalies. The one exception is the local re-run behind slide 2 (see Section 13).

---

## 3. Input normalisation

**What.** Chose the input representation for all models.

**Why.**
- The first local attempt (`fly_novelty.py`, log depth with per-spectrum mean removal, on CPU) was stopped when the user asked for normalised spectra and Modal GPU compute.
- The user was offered four options: per-spectrum z-score, min–max, divide by the mean, or a pre-normalised file. The user chose per-spectrum z-score. It keeps only the spectral shape, which loosely mirrors divisive normalisation between olfactory receptor neurons and projection neurons in the fly.

**How.**
1. Each spectrum is z-scored over its 256 bins: (depth − mean) / std.
2. Each channel is then standardised with the mean and std of the 78,180 training normals ("chan-std"). Only training-normal statistics are used.

These inputs were saved as `fly_inputs.npz` (float32, about 101 MB) and staged to Modal.

**Result.**
- Channel standardisation clearly helps the fly circuit. Comparing the val-selected best configuration at each Kenyon-cell count in the round-1 grid, test AUC with vs without it is 0.716 vs 0.649 (2,560 KCs), 0.741 vs 0.664 (10,240) and 0.751 vs 0.688 (40,960). That is a gain of +0.06 to +0.08. The earlier summary's "+~0.05" understated it.
- For PCA the two options are close (Section 6).
- From the benchmark onward, every model receives exactly these inputs.

---

## 4. Compute setup

**What.** Ran the heavy jobs on the user's Modal account (A10G GPU, 8 CPU, 32 GB), as the user requested.

**Why.** Projecting 98k spectra into up to 164k Kenyon cells, with top-k selection, is dense GPU linear algebra. On the GPU it takes seconds; on the local CPU it is slow.

**How.**
- Images:
  - Fly circuit and MLP: a lean numpy + torch image (`torch_gpu_lean`).
  - Random forest: a cuML image (`cuml_gpu`).
- Only one container is allowed at a time, so the random-forest and torch jobs ran sequentially.
- The GPU jobs return raw per-spectrum score arrays (`.npz`). All AUCs, thresholds and selection were computed locally with scikit-learn.

**Result.**

| Job | GPU wall time |
|---|---|
| Fly grid, round 1 + kNN | 25 s |
| Fly grid, round 2 | 37 s |
| Fly (50k) + MLP benchmark | ≈20 s |
| Random forest | ≈9 s |
| Trained-fly variants | 199 s |

Every container was closed after use.

---

## 5. The Fly Bloom Filter model

**What.** Implemented the mushroom-body novelty detector.

**Why.**
- The circuit is a biologically motivated, label-free novelty detector. It expands the input sparsely and at random, applies winner-take-all, and uses an output synapse that habituates to familiar inputs.
- It is a candidate tool for flagging spectra that contain unmodelled chemistry.

**How** (scripts [fly_gpu.py]({{artifact:60305a87-820e-4a49-b551-bdd972f84380}}) and [fly_gpu_r2.py]({{artifact:e7945834-b0cc-423a-bb2a-b69aa94d6403}})):

| Stage | Biological analogue | Implementation | Trained? |
|---|---|---|---|
| Input | ORN → PN | Per-spectrum z-score, then per-channel standardisation with training statistics | Fixed (scaler from train normals) |
| Expansion | PN → KC | m Kenyon cells, each summing s randomly chosen inputs with binary weights; seeded `1000*seed+7` | Fixed random |
| Sparsification | APL inhibition | Winner-take-all: the top round(frac·m) KCs are set to 1 | Fixed rule |
| Readout | KC → MBON | w_j = (1−ε)^c_j, where c_j is the number of normal training spectra that activate KC j | One unsupervised counting pass |
| Score | MBON output | Novelty = mean w_j over the active KCs (higher = more novel) | — |

There is no loss function, no backpropagation and no epochs, and the readout never sees an anomaly. Setting ε = 1 gives the binary Bloom filter ("has this KC ever fired?").

**Result.** The circuit runs end-to-end on the GPU in seconds. The schematic below shows fixed parts in gray, the learned readout in red and active KCs in blue. It is drawn schematically with 12 PNs, 28 KCs and 2 inputs per KC.

![Fly circuit architecture (gray fixed, red learned, blue active KCs)]({{artifact:ebaec389-a297-413f-af81-e88ed986d048}})

---

## 6. Original protocol: hyperparameter grid and unsupervised baselines

**What.**
- Swept the fly hyperparameters, selecting on validation AUC, which used the 500 validation anomalies.
- Compared the fly circuit with two unsupervised baselines in the same input space: PCA reconstruction residual and k-nearest-neighbour distance.

**Why.**
- The first step was to establish the best achievable fly performance and to see how it scales with expansion size.
- The baselines put that number in context against standard novelty detectors.

**How.**
- **Round 1:** chan-std on/off × m ∈ {2,560, 10,240, 40,960} × s ∈ {6, 26, 64} × frac ∈ {1%, 5%} × ε ∈ {1e-4 … 0.1} (7 values), with 3 wiring seeds each. That is 252 configurations and 756 runs.
- **Round 2:** AUC was still rising with m and ε. Round 2 therefore used chan-std on, m ∈ {40,960, 81,920, 163,840}, s ∈ {6, 26}, frac ∈ {1%, 5%} and ε ∈ {0.03, 0.1, 0.3, 1.0 (binary)}, again with 3 seeds. That is 48 configurations and 144 runs. Every run is in [fly_grid_auc.csv]({{artifact:ff1e2a95-e98b-423a-b185-685904e93231}}).
- **PCA residual:** fitted on the training normals, with the score = squared reconstruction error. Components ∈ {5, 10, 20, 40, 80, 120, 160, 200, 230, 250}, chan-std on and off, selected on validation AUC.
- **kNN:** exact Euclidean distance to the k-th nearest training normal, k ∈ {1, 5, 10}, computed on the GPU.
- In this protocol, detection rates at 1% and 5% FPR were computed with thresholds taken from the **test** normals. The later benchmark switched to validation-calibrated thresholds (Section 8).

**Result.** Summary in [method_summary.csv]({{artifact:39989057-7778-41dc-a138-af2f851a1899}}):

| Method | Configuration | Val AUC | Test AUC | Detection at 1% FPR | at 5% FPR |
|---|---|---|---|---|---|
| Fly Bloom Filter | chan-std, m = 163,840, s = 6, 1% active, ε = 0.3 | 0.770 | 0.762 ± 0.006 | 0.48 | 0.55 |
| PCA residual | chan-std, 230 components | 0.849 | 0.847 | 0.63 | 0.70 |
| 1-NN distance | chan-std | 0.722 | 0.741 | 0.35 | 0.43 |

- **Kenyon-cell scaling** (val-selected best configuration at each m, test AUC): 0.716 (2,560), 0.741 (10,240), 0.752 (40,960), 0.759 (81,920), 0.762 (163,840). Returns diminish but have not fully plateaued.
- **Inputs per KC:** 6, 26 and 64 inputs per KC perform about the same.
- **Graded vs binary readout:** the graded readout beats the binary one. At m = 41k / 82k / 164k, the best val AUC is 0.753 / 0.764 / 0.770 with ε = 0.3, against 0.722 / 0.736 / 0.750 with ε = 1.
- **PCA vs number of components:** PCA AUC rises steadily with the number of components up to 230 (val 0.849), then drops at 250 (val 0.827).

Per-abundance test AUC, from [auc_by_abundance_test.csv]({{artifact:b04e78c1-9873-4e17-bf67-99544b2917e2}}):

| log X bin | n test anomalies | Median peak excess (ppm) | Fly | PCA | 1-NN |
|---|---|---|---|---|---|
| −9 to −8 | 73 | 0.085 | 0.507 | 0.519 | 0.522 |
| −8 to −7 | 82 | 0.79 | 0.487 | 0.652 | 0.487 |
| −7 to −6 | 100 | 7.9 | 0.667 | 0.882 | 0.649 |
| −6 to −5 | 67 | 21 | 0.906 | 0.983 | 0.842 |
| −5 to −4 | 92 | 36 | 0.985 | 0.999 | 0.933 |
| −4 to −3 | 86 | 70 | 1.000 | 1.000 | 0.990 |

**Interpretation.**
- PCA's lead comes from the −8 to −5 range. A weak new-species feature pushes a spectrum slightly off the low-dimensional subspace that normal spectra occupy, and the reconstruction residual measures that shift directly.
- Random hashing into Kenyon cells maps similar spectra to similar codes, which largely hides such small shifts.
- At −8 to −7 PCA reaches 0.65, so "every method is at chance below 1 ppm" holds only for the fly circuit and kNN, not for PCA.

![Original protocol — (a) test AUC per abundance bin for fly, PCA and 1-NN; (b) fly test AUC vs number of Kenyon cells]({{artifact:45c8715e-99e0-4415-9a32-28d6046044dc}})

---

## 7. Is the fly circuit trained? (explanation for the user)

**What.** Answered the user's question about which parts of the network learn, and how.

**Why.** "Learning" in the FBF is not gradient training, and the role the anomalies play in model selection needed to be stated explicitly.

**How.** Traced every stage in the code (table in Section 5).

**Result.**
- Only the KC→MBON weights learn, in one unsupervised counting pass over the 78,180 normal training spectra.
- No anomaly enters the learning itself. In the original protocol, however, the 500 validation anomalies were used to pick m, s, the active fraction, ε and the chan-std option, and the PCA and kNN baselines were tuned the same way.
- The test anomalies were never used for any choice.
- This leakage of anomaly information into model selection motivated the protocol revision in Section 8.

---

## 8. Benchmark: unsupervised fly vs supervised MLP and random forest

**What.** Rebuilt the comparison with no anomalies in validation and the fly circuit fixed at 50,000 KCs, and benchmarked it against an MLP and a random forest.

**Why.**
- The user asked to remove anomalies from validation, to fix the KC count at 50k and to benchmark against an MLP and a random forest.
- Two decisions were put to the user:
  - **Benchmark type.** The user chose supervised classifiers (normal vs anomalous labels) over an unsupervised autoencoder / Isolation Forest pairing. This shows the ceiling when the anomaly type is known in advance.
  - **Tuning policy.** The user chose fixed a-priori defaults, so no anomaly information enters any choice.

**How** (scripts [bench_torch.py]({{artifact:be35c022-ea93-4b0f-823f-73f09f907227}}), [bench_rf.py]({{artifact:698ecbe6-b789-4453-bd4a-3cb124cd7b34}})):
- **Validation:** the 9,772 normals only. They are used solely to set alarm thresholds at the 99th and 95th percentiles of each model's validation scores (1% and 5% FPR). There is no tuning and no early stopping.
- **Fly circuit:** unsupervised, normals only. m = 50,000, s = 6, 5% active (K = 2,500), ε = 0.3.
- **MLP:** 256-512-256-1, ReLU, dropout 0.1, Adam 1e-3, batch 512, a fixed 30 epochs. Loss is BCE with pos_weight = 78,180/500. Score = logit.
- **Random forest (cuML):** 300 trees, max depth 16, max_features = sqrt, n_bins = 128. cuML has no class weights, so each training anomaly was replicated 156 times. Score = P(anomalous).
- **Supervised training set:** 78,180 normals plus the 500 former validation anomalies.
- **Test set:** unchanged.
- **Seeds:** 3 per model. For the fly circuit the seed sets the wiring; for the MLP and random forest it sets initialisation and bootstrap sampling.

**Result** ([benchmark_summary.csv]({{artifact:94c5a15b-e9ba-4445-bf99-9125bcc25744}}), [benchmark_per_seed.csv]({{artifact:4614e282-d87a-43fd-af30-c46bef3eb077}})):

| Model | Test AUC | Detection at val-calibrated 1% FPR | Realised test FPR | Detection at 5% | Realised test FPR |
|---|---|---|---|---|---|
| Fly (unsupervised) | 0.751 ± 0.007 | 0.49 | 1.09% | 0.54 | 4.97% |
| Random forest | 0.803 ± 0.002 | 0.45 | 0.67% | 0.51 | 4.64% |
| MLP | 0.856 ± 0.009 | 0.60 | 0.98% | 0.64 | 5.03% |

- **Cost of the protocol change.** Removing validation anomalies and fixing the defaults cost the fly circuit little: 0.762 tuned at 164k KCs vs 0.751 untuned at 50k KCs.
- **Where the models differ.** Every model is at chance at log X −9 to −8 and at about 1.0 at −4 to −3. At −8 to −7 the MLP reaches 0.73, the random forest 0.60 and the fly circuit 0.50. At −7 to −6 they reach 0.88, 0.78 and 0.64.
- **Low-FPR comparison.** At 1% FPR the label-free fly circuit detects more than the random forest (0.49 vs 0.45). The random forest's realised FPR is only 0.67%, which slightly understates its detection rate.
- **MLP training.** The MLP's training loss was still falling at epoch 30 (0.90 → 0.75), so its AUC is a lower bound.

![Benchmark — unsupervised fly vs supervised random forest and MLP]({{artifact:7494df26-d2d0-49bc-a355-9cc3370ba102}})

---

## 9. Supervised ("trained") fly-circuit variants

**What.** Trained the fly circuit with the same 500 labelled anomalies, in two variants.

**Why.** The user asked what happens if the fly network is also trained. The two variants separate the value of the random expansion itself from the value of learning the expansion.

**How** ([bench_fly_trained.py]({{artifact:0b0b8f4b-d47a-466a-9557-5717b2b15c2d}})):
- **flyread** (biologically faithful):
  - PN→KC stays fixed, random and binary, and winner-take-all outputs a binary code.
  - Only the KC→MBON readout learns, as a logistic readout: 50,001 parameters. This mirrors dopamine-gated plasticity, which acts only at KC→MBON synapses.
  - The model is exactly logistic regression on sparse random binary features.
- **flyfull** (not biological):
  - Each KC keeps its 6 random inputs, but their strengths are learnable (300,000 weights, initialised to 1).
  - The winners keep their graded activations.
  - The readout is learned too, trained end-to-end: about 350,001 effective parameters. The MLP has 263,169 for comparison.
  - Gradients reach a KC's input weights only when that KC is among a spectrum's top 2,500, because top-k acts as a non-differentiable per-step mask.
- **Shared settings** (same as the MLP): the KC code is scaled by 1/√2,500. The readout is initialised at zero. Training uses weighted BCE, Adam 1e-3, batch 512 and 30 epochs, with no weight decay, dropout, early stopping or augmentation.
- **Wiring:** both variants use the same wiring seeds as the untrained fly, so all three fly variants share identical connectivity.

**Result** ([benchmark_summary_with_trained_fly.csv]({{artifact:82cab05e-b627-4634-8ac5-334ad0235fb5}}), [benchmark_per_seed_with_trained_fly.csv]({{artifact:6e76a672-23a4-4f2b-ac4d-dfc20b7d703b}})):

| Model | Test AUC | Detection at 1% FPR | at 5% | AUC by log X bin (−9→−3) |
|---|---|---|---|---|
| Fly, untrained | 0.751 ± 0.007 | 0.49 | 0.54 | 0.49 / 0.50 / 0.64 / 0.88 / 0.96 / 1.00 |
| Fly, trained readout | 0.815 ± 0.001 | 0.50 | 0.55 | 0.48 / 0.63 / 0.80 / 0.95 / 0.99 / 1.00 |
| Fly, fully trained | 0.832 ± 0.003 | 0.54 | 0.59 | 0.50 / 0.68 / 0.83 / 0.96 / 0.99 / 1.00 |
| Random forest | 0.803 ± 0.002 | 0.45 | 0.51 | 0.50 / 0.60 / 0.78 / 0.92 / 0.98 / 1.00 |
| MLP | 0.856 ± 0.009 | 0.60 | 0.64 | 0.51 / 0.73 / 0.88 / 0.97 / 1.00 / 1.00 |

- **Random expansion alone.** A learned readout on the fixed random 50k-KC code already beats the random forest.
- **Learning the input weights** adds about 0.02 AUC. The remaining ~0.02 gap to the MLP is hypothesised to come from the 6-inputs-per-KC limit and the single linear layer after winner-take-all. That ablation was not run.
- **Where the gain shows.** The gain from supervision is concentrated at log X −8 to −6, about 1–8 ppm, and barely shows at 1% FPR.
- **Training length.** Training losses were still falling at epoch 30 (seed 0: flyread 0.852 → 0.613, flyfull 0.750 → 0.576 from epoch 10 to 30). Supervised AUCs are therefore lower bounds.
- **Generalisation.** The trained variants, like the MLP and random forest, learn this specific absorber's 3.0 / 4.0 µm signature. They give up the untrained circuit's ability to flag an absorber it has never been told about, and no model was tested on an unseen species.

![Fly circuit with and without training, against random forest and MLP]({{artifact:cffca9af-7ff7-441a-8bb5-12efe2b96812}})

The minimal-text architecture diagram of the trained variants was made at the user's request: only layer names and sizes, plus which weights are trained. Red marks KC→MBON, learned in both variants; orange marks PN→KC, learned in flyfull only. A vector copy is in [fly_trained_architecture.svg]({{artifact:c56568f3-5865-4cde-9fbd-b5d770dd69b3}}).

![Trained fly circuit architecture]({{artifact:2382ecc4-098f-4b8c-97e5-714fd038d15e}})

---

## 10. PCA variance spectrum of the normalised spectra

**What.** Plotted explained variance against principal-component number for the normalised training normals.

**Why.** The aim was to understand why the PCA-residual detector needed 230 components, and how much structure the normalised spectra really carry.

**How.**
- PCA was fitted on the 78,180 training normals (per-spectrum z-score, then channel standardisation).
- Left panel: explained-variance ratio per component, log scale.
- Right panel: cumulative unexplained variance, log scale, with the 99%, 99.9% and 99.99% points marked.
- The null 256th component was omitted. At the user's request, a marker line for the 230-component baseline was removed as not required.

**Result.**

| Components | Variance explained |
|---|---|
| 1 | 32.4% |
| 7 | 90% |
| 19 | 99% |
| 44 | 99.9% |
| 85 | 99.99% |
| 148 | 99.999% |
| 230 | 1 − 1.9 × 10⁻⁷ |

- The 256th eigenvalue is about 1e-19, because the per-spectrum z-score removes one degree of freedom.
- The 230-component residual scores spectra only along directions carrying 10⁻⁴–10⁻⁷ of the variance. Its advantage therefore depends on the spectra being noiseless. With realistic noise, most components beyond about 50 would be swamped by it.

![Explained variance vs PCA component for normalised training spectra]({{artifact:d5ec598a-0719-41b4-a807-909b0b053264}})

---

## 11. Slide figures

**What.** Made six 16:9 figures for slides, each carrying one message, with a fixed colour per model:

| Model | Colour |
|---|---|
| Fly, no labels | #6BAED6 |
| Fly, trained readout | #2171B5 |
| Fly, fully trained | #08306B |
| Random forest | #A6A6A6 |
| MLP | #404040 |

**Why.** The user asked for 5–6 presentation-ready figures summarising the fly-network experiment.

**How.** Values were read from the saved summary tables. Each title was checked against the data underneath it, and text overlap was checked programmatically.

**Result.**

| Slide | Message |
|---|---|
| [slide1_anomaly_signal.png]({{artifact:24afa65e-d1c0-41ba-9b44-92fb0727ffc7}}) | A typical anomaly against its twin, with a difference strip; peak excess for all 1,000 anomalies (median 7 ppm) |
| [slide2_fly_score_distributions.png]({{artifact:f69d3901-e4a0-4ca3-9440-20194103c1db}}) | Untrained-fly score distributions per abundance bin, with the val-calibrated 1% FPR threshold (log₁₀ score ≈ −3.6) |
| [slide3_overall_auc.png]({{artifact:7c94eac3-08a3-45f4-b2f5-8532ab2a6d88}}) | Overall test AUC for the five models, with individual seeds shown |
| [slide4_auc_vs_abundance.png]({{artifact:be6b15c7-4dc1-41c9-ba61-872fbf8c3330}}) | AUC per abundance bin for the five models |
| [slide5_detection_at_fixed_fpr.png]({{artifact:cee21758-713d-4f78-89d0-e6d3d33a12c4}}) | Detection rate at 1% and 5% FPR |
| [slide6_fly_kc_scaling.png]({{artifact:ee8333ad-cd52-4504-888f-9d33f2fd1593}}) | Untrained-fly AUC vs KC count, from the original grid, with the 50k benchmark setting as a separate marker |

Notes on slide 2:
- Detected fractions at the 1% threshold are 0 / 6 / 23 / 71 / 86 / 100% for log X bins −9 → −3.
- The x-axis is cut at log₁₀ score −80, which hides 14% of normals and 7% of anomalies, all on the familiar side.
- Slide 2 comes from a local CPU re-run, because the original score arrays had been swept from the workspace. Its seed AUCs are 0.735 / 0.754 / 0.748, and seed 1 is plotted. Section 13 describes an issue with its anomaly set.

![Slide 2 — untrained fly novelty-score distributions by abundance]({{artifact:f69d3901-e4a0-4ca3-9440-20194103c1db}})
![Slide 5 — detection rate at fixed false-alarm rates]({{artifact:cee21758-713d-4f78-89d0-e6d3d33a12c4}})
![Slide 6 — untrained fly AUC vs Kenyon-cell count]({{artifact:ee8333ad-cd52-4504-888f-9d33f2fd1593}})

---

## 12. False-alarm rate, and why 1%

**What.** Explained the false-alarm-rate (FPR) operating point used in slide 5 and in the benchmark tables.

**Why.** The user asked what the false-alarm rate is and why 1% was chosen.

**How / Result.**
- **Definition.** FPR is the fraction of normal spectra flagged as anomalous.
- **Threshold.** Each model's threshold is the 99th percentile of its scores on the 9,772 validation normals, using no labels. That fixed threshold is then applied to the test set. The realised test FPR is 0.67–1.11% across models.
- **Why 1%.** It is a protocol choice, not a physics result. Anomalies are rare, so false alarms dominate a flagged list:
  - At 1% prevalence, TPR ≈ 0.5 and FPR 1%, only about 1 in 3 flags is real. At 5% FPR it is about 1 in 10.
  - A stricter 0.1% would leave only about 10 validation normals above the threshold, which makes it noisy to estimate.
- **AUC vs low-FPR detection.** The two can disagree. A trained fly readout gains +0.065 AUC but only +0.01 detection at 1% FPR.

---

## 13. Data-integrity audit (this session)

**What.** While compiling this report, the per-bin "median peak excess" values were cross-checked across artifacts.

**Why.** Earlier notes recorded two disagreeing sets of per-bin ppm values. The earlier one ([auc_by_abundance_test.csv]({{artifact:b04e78c1-9873-4e17-bf67-99544b2917e2}})) was described as having an "unrecovered definition".

**How.**
- Recomputed peak excess from the raw arrays for the benchmark test anomalies, the other 500 anomalies and all 1,000.
- Read the plotting code from the slide session.

**Result.**
1. **The table definition is now resolved.** [auc_by_abundance_test.csv]({{artifact:b04e78c1-9873-4e17-bf67-99544b2917e2}}) gives the median of max(anomaly − twin) over the benchmark test anomalies: 0.085 / 0.79 / 7.9 / 21 / 36 / 70 ppm. These are the correct labels for the benchmark AUCs.
2. **Slide 4's ppm labels come from the wrong subset.** Its labels (0.076 / 0.84 / 6.3 / 12 / 45 / 82 ppm) were computed over anomaly rows 500–999 in file order, not over the randomised test split. Only 235 of those 500 anomalies are in the benchmark test set. The AUC curves on slide 4 are correct; only the ppm labels under the x-axis are off.
3. **Slide 2 uses the same rows-500–999 subset as its test anomalies.** Its normal split is identical to the benchmark's (checked). For the unsupervised fly this is still a valid held-out evaluation, because it never sees anomalies. It is not, however, the same anomaly set as the other slides, and 265 of its anomalies were training anomalies for the supervised models.
4. **Slide 1 is unaffected.** Its scatter and bin medians use all 1,000 anomalies.

**Recommended fix (not yet applied).** Recompute slide 4's ppm labels and re-run slide 2 on the benchmark test split. Both take a few minutes on the local CPU.

---

## 14. Limitations and open items

1. **Noiseless spectra.** All AUCs are upper bounds. With observational noise, the chance floor moves to higher abundances, and the PCA-residual advantage from low-variance tail components would largely vanish.
2. **No generalisation test.** The supervised models, including the trained fly variants, learn this absorber's specific bands. Their performance on an unseen species, where the untrained fly circuit is designed to help, has not been tested.
3. **Undertrained supervised models.** All supervised runs stopped at a fixed 30 epochs with losses still falling, so their AUCs are lower bounds.
4. **One data split.** A single data split (seed 0) was used, and only model or wiring seeds were varied. Each abundance bin has only 67–100 test anomalies, so per-bin AUCs have sizeable sampling error that the ± values do not capture.
5. **Original-protocol tuning used labels.** The original-protocol results (fly 0.762, PCA 0.847, kNN 0.741) were tuned on validation anomalies, and their detection rates used test-normal thresholds. They are not directly comparable to the benchmark numbers.
6. **No unsupervised baselines in the benchmark.** PCA residual was the strongest unsupervised method but was not re-run under the no-tuning benchmark protocol. An unsupervised baseline (autoencoder or Isolation Forest) was offered but not chosen.
7. **Ablation not run.** The ablation separating the 6-inputs-per-KC limit from the single post-WTA linear layer was not run.
8. **Per-spectrum scores were not saved.** They existed only in the workspace and have been swept. ROC curves, or detection across a range of FPRs, require re-running [bench_torch.py]({{artifact:be35c022-ea93-4b0f-823f-73f09f907227}}), [bench_rf.py]({{artifact:698ecbe6-b789-4453-bd4a-3cb124cd7b34}}) and [bench_fly_trained.py]({{artifact:0b0b8f4b-d47a-466a-9557-5717b2b15c2d}}). The untrained fly re-runs locally in about 2 minutes.

---

## 15. Reproducibility and artifact index

**Split recipe:**
```python
X = np.load('binned_prt_spec.npy')[1000:]
rng = np.random.default_rng(0)
idx = rng.permutation(len(X))
tr, va, te = idx[:int(.8*n)], idx[int(.8*n):int(.9*n)], idx[int(.9*n):]
aidx = rng.permutation(1000)
ava, ate = aidx[:500], aidx[500:]   # same rng, drawn after idx
```

**Inputs:** z-score each spectrum over its 256 bins, then standardise each channel with training-normal mean and std (+1e-8). The KC wiring seed is `1000*seed + 7`.

**Scripts:**
- [fly_gpu.py]({{artifact:60305a87-820e-4a49-b551-bdd972f84380}}): fly grid round 1 + kNN.
- [fly_gpu_r2.py]({{artifact:e7945834-b0cc-423a-bb2a-b69aa94d6403}}): fly grid round 2, up to 163,840 KCs.
- [bench_torch.py]({{artifact:be35c022-ea93-4b0f-823f-73f09f907227}}): untrained fly at 50k + MLP.
- [bench_rf.py]({{artifact:698ecbe6-b789-4453-bd4a-3cb124cd7b34}}): cuML random forest.
- [bench_fly_trained.py]({{artifact:0b0b8f4b-d47a-466a-9557-5717b2b15c2d}}): flyread / flyfull.

**Tables:**
- [method_summary.csv]({{artifact:39989057-7778-41dc-a138-af2f851a1899}})
- [auc_by_abundance_test.csv]({{artifact:b04e78c1-9873-4e17-bf67-99544b2917e2}})
- [fly_grid_auc.csv]({{artifact:ff1e2a95-e98b-423a-b185-685904e93231}})
- [benchmark_summary.csv]({{artifact:94c5a15b-e9ba-4445-bf99-9125bcc25744}})
- [benchmark_per_seed.csv]({{artifact:4614e282-d87a-43fd-af30-c46bef3eb077}})
- [benchmark_summary_with_trained_fly.csv]({{artifact:82cab05e-b627-4634-8ac5-334ad0235fb5}})
- [benchmark_per_seed_with_trained_fly.csv]({{artifact:6e76a672-23a4-4f2b-ac4d-dfc20b7d703b}})

**Figures:**
- [fly_architecture.png]({{artifact:ebaec389-a297-413f-af81-e88ed986d048}}) / [fly_architecture.svg]({{artifact:59b42cb6-74b6-4791-86a6-1d4748b8e5ae}})
- [fly_anomaly_results.png]({{artifact:45c8715e-99e0-4415-9a32-28d6046044dc}})
- [benchmark_fly_mlp_rf.png]({{artifact:7494df26-d2d0-49bc-a355-9cc3370ba102}})
- [benchmark_fly_trained.png]({{artifact:cffca9af-7ff7-441a-8bb5-12efe2b96812}})
- [fly_trained_architecture.png]({{artifact:2382ecc4-098f-4b8c-97e5-714fd038d15e}}) / [fly_trained_architecture.svg]({{artifact:c56568f3-5865-4cde-9fbd-b5d770dd69b3}})
- [pca_variance_normalized.png]({{artifact:d5ec598a-0719-41b4-a807-909b0b053264}})
- slides 1–6 (Section 11)
