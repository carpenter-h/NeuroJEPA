# NeuroJEPA

Does masked embedding prediction with SIGReg improve [GeoNIRS](https://arxiv.org/abs/2610.17845) fine-tuning for two-object versus four-object recall? On the [Kernel Cognitive Aging](https://huggingface.co/datasets/KernelCo/cognitive-aging/tree/b55fbdcbffc7705f3f2b5b2c32203c41f995fe65) validation split, adding JEPA and SIGReg increased mean AUROC by **0.0452** across three seeds. Seed 42 accounted for most of the gain.

## Validation results

| Seed | BCE epoch | BCE AUROC | Joint epoch | Joint AUROC | Gain |
|---|---:|---:|---:|---:|---:|
| 42 | 10 | 0.6733 | 15 | 0.7691 | +0.0958 |
| 43 | 8 | 0.6935 | 14 | 0.7289 | +0.0353 |
| 44 | 7 | 0.6640 | 5 | 0.6683 | +0.0043 |
| **Mean** | | **0.6769** | | **0.7221** | **+0.0452** |

The paired participant bootstrap gave a 95% interval of **[+0.0074, +0.0816]** for the mean gain.

![Validation AUROC by seed and epoch, with dots at the selected epochs](figures/auroc.png)

![Validation ROC curves for the selected BCE and joint checkpoints for seeds 42, 43 and 44](figures/roc.png)

We used 1,458 training trials from 145 people and 318 validation trials from 30 others. We chose a common 17-epoch window retrospectively. Only epoch-end validation AUROC counted, with the earliest maximum winning. Gains use unrounded scores. The test split remains unscored.

[Paired intervals](figures/gains.png) use 10,000 draws of 30 participants with replacement (seed 10). Each draw keeps participants’ trials together and uses the same sample across methods and seeds. We averaged the three gains per draw and took the 2.5th and 97.5th percentiles. The intervals condition on the selected checkpoints and exclude tuning, selection and seed uncertainty.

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

[Classification BCE by update](figures/classification.png) shows the trailing 50-update mean for training and the full validation loss at each scheduled check. The [update log](results/steps.csv) retains every raw minibatch loss. BCE validates every update. Joint training does so in epoch 1, then every tenth update within each epoch and at update 183.

## Reproduce

From the repository root, rebuild [the table](results/table.md) and figures offline with Python 3.12, NumPy and Matplotlib. The aggregate logs determine checkpoint selection. Intervals come from the archived bootstrap and require fresh predictions to recompute.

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

For six independent fits, start with fresh output directories. Preparation downloads about 13.3 GB from [OpenNeuro](https://openneuro.org/datasets/ds009191/versions/1.0.1) and discards raw recordings after conversion. Keep data and run directories private.

```sh
python -m neurojepa.data --out data/full
python -m neurojepa.train data/full weights runs/full
```

Each fit starts from the same pretrained encoder and runs 17 epochs of 183 updates (AdamW, learning rate 3e-5, weight decay 0.01, batch size 8, gradient norm limit 1). Training runs sequentially and reloads each best checkpoint to verify AUROC before writing `runs/full/evaluation.json`. Append `--evaluate-only` to repeat evaluation. CUDA nondeterminism can change scores or selected epochs.

The weight command downloads and verifies the pinned [Braindecode GeoNIRS weights](https://huggingface.co/braindecode/geonirs-base-pretrained/tree/12dd709593b035f8510d90fdb4a19df6a1d5a9c8). We do not redistribute fine-tuned checkpoints because permission to share derivatives remains unconfirmed.
