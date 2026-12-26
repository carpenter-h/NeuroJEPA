# NeuroJEPA

Does masked embedding prediction with SIGReg improve [GeoNIRS](https://arxiv.org/abs/2610.17845) fine-tuning for two-object versus four-object recall? On the [Kernel Cognitive Aging](https://huggingface.co/datasets/KernelCo/cognitive-aging/tree/b55fbdcbffc7705f3f2b5b2c32203c41f995fe65) validation split, adding JEPA and SIGReg increased mean AUROC by **0.0525** across six seeds. The paired participant bootstrap gave a 95% interval of **[+0.0117, +0.0911]** for the mean gain.

Read the [technical report](REPORT.md) for the data preprocessing steps, model architecture, training equations, and six-seed evaluation.

## Validation results

| Seed | BCE epoch | BCE AUROC | Joint epoch | Joint AUROC | Gain |
|---|---:|---:|---:|---:|---:|
| 42 | 10 | 0.6733 | 15 | 0.7691 | +0.0958 |
| 43 | 8 | 0.6935 | 14 | 0.7289 | +0.0353 |
| 44 | 7 | 0.6640 | 5 | 0.6683 | +0.0043 |
| 45 | 4 | 0.6624 | 10 | 0.7335 | +0.0711 |
| 46 | 17 | 0.6797 | 12 | 0.7441 | +0.0644 |
| 47 | 14 | 0.6994 | 15 | 0.7436 | +0.0441 |
| **Mean** | | **0.6787** | | **0.7313** | **+0.0525** |

| Seeds | Mean gain and paired 95% interval | Validation curves | Loss |
|---|---|---|---|
| [42–44](results/table.md) | [+0.0452 (+0.0074 to +0.0816)](figures/gains.png) | [AUROC](figures/auroc.png) · [ROC](figures/roc.png) | [BCE](figures/classification.png) · [Log](results/steps.csv) |
| [45–47](results/replication/table.md) | [+0.0599 (+0.0140 to +0.1033)](figures/replication/gains.png) | [AUROC](figures/replication/auroc.png) · [ROC](figures/replication/roc.png) | [BCE](figures/replication/classification.png) · [Log](results/replication/steps.csv) |
| [42–47](results/all/table.md) | [+0.0525 (+0.0117 to +0.0911)](figures/all/gains.png) | [AUROC](figures/all/auroc.png) · [ROC](figures/all/roc.png) | [BCE](figures/all/classification.png) · [Mean log](results/all/mean_validation.csv) |

![Six-seed mean AUROC, ROC and classification loss during training and validation](figures/all/overview.png)

At the selected epochs, mean validation BCE fell from **0.7336 to 0.6456**. Each seed contributes equally. The mean validation loss curve uses the 323 updates shared by all twelve runs. The mean ROC averages true positive rates at common false positive rates.

[Selected scores](results/all/selected.csv) · [Paired gains](figures/all/gains.png) · [AUROC by seed](figures/all/auroc.png) · [ROC by seed](figures/all/roc.png) · [Loss by seed](figures/all/classification.png)

We used 1,458 training trials from 145 people and 318 validation trials from 30 others. We chose a common 17-epoch window retrospectively. Only epoch-end validation AUROC counted, with the earliest maximum winning. Gains use unrounded scores. The test split remains unscored.

We reloaded all 12 selected checkpoints and reproduced their validation AUROC and BCE exactly. For each of 10,000 bootstrap draws (seed 10), we sampled 30 participants with replacement and kept each person’s trials together. We used the same draw for all 12 models, computed joint minus BCE AUROC for each seed, then averaged those gains within each reported seed group. The 2.5th and 97.5th percentiles give the 95% intervals. These intervals condition on the selected checkpoints and exclude tuning, selection and seed uncertainty.

We reused validation participants for tuning. Fixed trial orders may reveal timing or session cues. Labels denote assigned load. These results cannot establish recall correctness, memory-specific decoding or the separate effects of JEPA and SIGReg.

## Method

Both methods fine-tune the student encoder and classifier with binary cross-entropy (BCE). Four-object trials are positive. GeoNIRS maps each fNIRS trial to 15 time patches of width 2,048. The classifier projects each patch to 32 features, zeros padded positions and flattens the sequence. A 64-unit hidden layer maps the 480 features to one logit.

```text
Full trial   → student → 15 × 2,048 ┬→ classifier → BCE
                                    └→ valid patches → SIGReg
Masked trial → student → two-layer transformer → predictions ┐
Full trial   → EMA teacher → masked-position targets ────────┴→ JEPA
```

Joint training masks a contiguous span of about 30% of valid time patches. The transformer predicts the missing embeddings from visible context. A full-view teacher follows the student by exponential moving average (momentum 0.996). JEPA averages cosine distance at masked positions. SIGReg compares 256 random projections of valid full-view student embeddings with a standard Gaussian. One optimizer step minimizes the combined loss.

$$
L = L_{\mathrm{BCE}} + L_{\mathrm{JEPA}} + 0.01 L_{\mathrm{SIGReg}}.
$$

The loss plots show a trailing 50-update mean for training and full validation BCE at each check. For seeds 45–47, both methods validate at updates 10, 20, …, 180 and 183 of each epoch. The log separates validation BCE (`val_classification`) from the total objective (`val_loss`). For seeds 42–44, BCE and the first joint epoch used denser validation after every update.

## Reproduce

From the repository root, rebuild the tables and figures offline with Python 3.12, NumPy and Matplotlib. The aggregate logs determine checkpoint selection. The chart reads the [six-seed estimate](results/all/bootstrap.json). Recomputing it requires validation predictions for all six model pairs in the same trial order. Pass the validation rows and six pairs of BCE and joint logits to `neurojepa.metrics.paired`.

```sh
python -m neurojepa.report
```

For the full comparison use Linux x86-64 with one BF16-capable CUDA GPU. Apple silicon supports the CPU smoke test. Install with [uv](https://docs.astral.sh/uv/).

```sh
uv venv --python 3.12
source .venv/bin/activate
uv pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu130 --index-strategy unsafe-best-match
python -m neurojepa.weights weights
GEONIRS_WEIGHTS=weights python -m unittest discover -s tests
```

For a quick CPU check, run both methods for two epochs on one recording per split with 32 optode pairs.

```sh
python -m neurojepa.data --out data/small --limit-per-split 1
python -m neurojepa.train data/small weights runs/small --smoke
```

Prepare the data once. Use a fresh output directory for each group of six fits. Preparation downloads about 13.3 GB from [OpenNeuro](https://openneuro.org/datasets/ds009191/versions/1.0.1) and discards raw recordings after conversion. Keep data and run directories private.

```sh
python -m neurojepa.data --out data/full
python -m neurojepa.train data/full weights runs/full
python -m neurojepa.train data/full weights runs/replication --seeds 45 46 47 --every-ten
```

Each fit starts from the same pretrained encoder and runs 17 epochs of 183 updates (AdamW, learning rate 3e-5, weight decay 0.01, batch size 8, gradient norm limit 1). Training runs sequentially and reloads each best checkpoint to verify AUROC before writing `evaluation.json` in the run directory. Append `--evaluate-only` to repeat evaluation. CUDA nondeterminism can change scores or selected epochs.

The weight command downloads and verifies the pinned [Braindecode GeoNIRS weights](https://huggingface.co/braindecode/geonirs-base-pretrained/tree/12dd709593b035f8510d90fdb4a19df6a1d5a9c8). We do not redistribute fine-tuned checkpoints because permission to share derivatives remains unconfirmed.
