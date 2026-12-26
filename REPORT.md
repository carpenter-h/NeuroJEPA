# NeuroJEPA · Predicting spatial memory load from fNIRS

I tested whether predicting hidden brain-signal embeddings during training helps GeoNIRS distinguish two-object from four-object recall trials. I fine-tuned the same pretrained encoder on Kernel’s Cognitive Aging dataset twice per seed. The supervised baseline learned to classify each trial. NeuroJEPA also learned to predict hidden embeddings and used a regularizer called SIGReg.

**Mean validation AUROC rose from 0.6787 to 0.7313.** NeuroJEPA improved on the supervised baseline in all six paired runs. The mean gain was **+0.0525**, with a paired 95% participant bootstrap interval of **[+0.0117, +0.0911]**. Mean validation binary cross-entropy (BCE) fell from 0.7336 to 0.6456.

These are exploratory results from **30 validation participants**, reused for tuning and checkpoint selection. The comparison measures the combined effect of adding masked embedding prediction and SIGReg. The official test split remains unscored.

![Six paired AUROC gains and the participant bootstrap interval for the mean](figures/all/gains.png)

*Each point compares two runs with the same seed. The interval describes variation across resampled participants with the trained models held fixed.*

**Reading guide** · [Architecture](#3-one-student-encoder-two-training-tasks) · [Loss and updates](#4-regularization-and-the-joint-update) · [Results](#6-results) · [Limitations](#7-what-would-change-the-interpretation) · [Mathematical appendices](#appendix-a-signal-processing)

## 1. Why predict hidden embeddings?

A recall trial gives the classifier one label. A 24-second recording also contains 12 two-second patches. If I temporarily hide four of them, I can ask the network to make four additional predictions using only the surrounding context.

The idea comes from [joint-embedding predictive architectures (JEPA)](https://arxiv.org/abs/2301.08243). A teacher network converts the full recording into a sequence of feature vectors, or embeddings. A student network sees a gap and learns to predict the teacher’s vectors there. Those vectors can summarize temporal and spatial relationships across the recording. The predictor never has to reconstruct every photon count.

The hypothesis is that learning these relationships helps the same encoder classify memory load in new participants. A competing explanation is that the model learns predictable properties of the recording protocol. The experiment below measures the change in classification performance. Establishing which features drive it requires further controls.

## 2. Data and prediction target

[Kernel’s Cognitive Aging dataset](https://huggingface.co/datasets/KernelCo/cognitive-aging/blob/b55fbdcbffc7705f3f2b5b2c32203c41f995fe65/README.md) contains 4,116 recordings from 480 adults aged 18 to 87. Kernel Flow2 headsets recorded time-domain functional near-infrared spectroscopy (fNIRS) during cognitive tasks and rest. Light absorption lets us estimate changes in oxygenated and deoxygenated hemoglobin, which provide an indirect measure of brain activity.

I used the spatial recall task. Participants had to remember where either two or four objects had appeared. Each labeled block supplied one trial, from its recorded onset to its end. The target was the **assigned number of objects**. A participant could answer incorrectly and the trial would keep the same label.

```math
y_b =
\begin{cases}
0 & \text{two locations to remember},\\[0pt]
1 & \text{four locations to remember}.
\end{cases}
```

| Official split | People | Recordings | Two objects | Four objects | Trials |
|---|---:|---:|---:|---:|---:|
| Training | 145 | 243 | 729 | 729 | 1,458 |
| Validation | 30 | 53 | 159 | 159 | 318 |
| **Total used** | **175** | **296** | **888** | **888** | **1,776** |

Each recording contributed six trials. Some people completed more than one recording. The official split keeps all recordings from the same person together. This matters for evaluation because trials from one person share physiology and recording conditions.

### From photon counts to model inputs

The [raw recordings](https://openneuro.org/datasets/ds009191/versions/1.0.1) provide photon counts at 690 and 905 nm. I used the sum of the photon arrival histogram at each wavelength. The preprocessing pipeline converts these intensities to changes in hemoglobin concentration, resamples at 5 Hz and standardizes each hemoglobin species within a recording. [Appendix A](#appendix-a-signal-processing) gives the equations.

For each trial, the input consists of up to 512 source–detector pairs, two traces per pair, and the 3D coordinates of both endpoints. With $C$ pairs, the signal and geometry arrays have shapes

```math
X_b\in(\mathbb R\cup\{\mathrm{NaN}\})^{2C\times150},\qquad G_b\in\mathbb R^{C\times6}.
```

At 5 Hz, 150 samples allow up to 30 seconds. Shorter trials retain their original duration and use missing values for padding. For a pair to contribute to a two-second patch, at least eight of its ten samples must be valid in both hemoglobin traces. A patch is valid if at least one pair qualifies. The loader stores missing samples as NaNs. GeoNIRS uses the available samples to compute a validity mask.

## 3. One student encoder, two training tasks

![Full-trial classification, masked prediction, the moving-average teacher and the combined training loss](figures/training.png)

*In the diagram, Model 1 is the supervised baseline and Model 2 is NeuroJEPA. The full-trial classification path appears once because both methods use it. The signals and vector colors are illustrative.*

I initialized the student from [GeoNIRS-base](https://huggingface.co/braindecode/geonirs-base-pretrained/tree/12dd709593b035f8510d90fdb4a19df6a1d5a9c8) and fine-tuned the entire encoder. [GeoNIRS](https://arxiv.org/abs/2610.17845) processes the two hemoglobin species in separate temporal Transformers. Geometry-aware attention maps the variable number of sensor pairs to 16 latent channels. Each channel contributes 64 features per species at every valid time position.

```math
H_b=E_\theta(X_b,G_b),\qquad
h_{bi}\in\mathbb R^{2\times16\times64}\cong\mathbb R^{2048}.
```

Here $b$ indexes trials, $i$ indexes time patches and $\theta$ denotes the trainable student weights. Each embedding can depend on other visible patches through temporal attention. That is why the timing of masking matters.

### Full trial · Classify memory load

On the first pass, the student sees the entire trial. A learned affine projection compresses each 2,048-dimensional embedding to 32 features. Let $v_{bi}$ be one for a valid patch and zero otherwise. We zero missing slots **after** projection so the projection bias cannot fill them.

```math
r_{bi}=v_{bi}(W_r h_{bi}+b_r),\qquad W_r\in\mathbb R^{32\times2048}.
```

```math
u_b=[r_{b1};\ldots;r_{b15}]\in\mathbb R^{480}.
```

The classifier concatenates these vectors in time order. In the 24-second example, 12 patches contribute 384 features, and the last three slots contribute 96 zeros. A 64-unit hidden layer produces a single logit $a_b$. The sigmoid gives the estimated probability of the four-object condition.

```math
\begin{aligned}
d_b &= \mathrm{Dropout}_{0.1}\!\left(\mathrm{GELU}(W_1u_b+b_1)\right),\\[0pt]
a_b &= w_2^\top d_b+b_2,\qquad
p_b=\sigma(a_b)=\frac{1}{1+\exp(-a_b)} .
\end{aligned}
```

For a batch of $B$ trials, the supervised objective is binary cross-entropy. The implementation uses its numerically stable logit form.

```math
\begin{aligned}
\mathcal L_{\mathrm{BCE}}
&=-\frac1B\sum_{b=1}^B
\left[y_b\log p_b+(1-y_b)\log(1-p_b)\right]\\[0pt]
&=\frac1B\sum_{b=1}^B\left[\mathrm{softplus}(a_b)-y_ba_b\right].
\end{aligned}
```

### Masked trial · Predict the teacher’s embeddings

NeuroJEPA adds a second pass through **the same student**. Let $V_b$ be its valid patch indices. Sample a contiguous span $M_b$ uniformly over feasible starts, with size

```math
m_b=\left\lfloor0.30\,|V_b|+0.5\right\rfloor,\qquad |M_b|=m_b.
```

If gaps in the recording prevent a single span, the sampler uses shorter valid spans. It hides all channels at the selected positions **before any temporal attention**. Masking already contextualized embeddings would allow the withheld signal to influence the visible vectors.

```math
X^{\mathrm{mask}}_{b,:,t}=
\begin{cases}
\mathrm{NaN} & 1+\lfloor t/10\rfloor\in M_b,\\[0pt]
X_{b,:,t} & \text{otherwise},
\end{cases}
\qquad t=0,\ldots,149.
```

Consider a 12-patch trial with patches 5 through 8 hidden. For patch 5, the teacher has seen the whole trial and supplies the target. The student encodes patches 1 through 4 and 9 through 12. A predictor takes those eight embeddings and a query at each hidden position. Its output at position 5 is the prediction for the teacher’s embedding at exactly that position. This is a within-trial prediction. The predictor can use context from both before and after the gap.

| Computation | Input | Output used for training |
|---|---|---|
| Student, full pass | Complete trial | Classification and SIGReg |
| Student, masked pass | Visible patches at their original positions | Context for the predictor |
| Teacher, full pass | Complete trial | Targets at hidden positions only |
| Predictor | Visible context and position-specific queries | Predicted embeddings at hidden positions |

Write $\bar\theta$ for the teacher’s weights. The teacher starts as a copy of the student, runs in evaluation mode and receives no gradients. The same geometry accompanies all three encoder passes.

```math
C_b=E_\theta(X_b^{\mathrm{mask}},G_b),\qquad
T_b=\mathrm{stopgrad}\!\left(E_{\bar\theta}(X_b,G_b)\right).
```

The predictor projects visible embeddings to width 128. At each hidden position it inserts the same learned query $q$, then adds the learned positional embedding $e_i$. The position tells the predictor which missing patch it is estimating.

```math
s_{bi}=e_i+
\begin{cases}
W_c C_{bi}+b_c & i\in V_b\setminus M_b,\\[0pt]
q & i\in M_b .
\end{cases}
```

```math
P_{bi}=W_o\,[\mathrm{Transformer}_\phi(S_b)]_i+b_o
\in\mathbb R^{2048},\qquad i\in M_b .
```

The predictor has two pre-normalized Transformer layers, four heads, feed-forward width 256 and a final layer normalization. It excludes genuinely missing positions from attention. The learned queries at deliberately hidden positions participate in attention.

### JEPA loss

For each masked patch, compare the predicted vector $P_{bi}$ with the teacher target $T_{bi}$. Let $K=\sum_b |M_b|$. The implementation gives every hidden patch equal weight across the minibatch.

```math
\cos(p,t)=
\frac{p^\top t}
{\max(\lVert p\rVert_2,\epsilon)\max(\lVert t\rVert_2,\epsilon)},
\qquad \epsilon=10^{-8}.
```

```math
\mathcal L_{\mathrm{JEPA}}=
\frac{1}{K}\sum_{b=1}^B\sum_{i\in M_b}
\left[1-\cos(P_{bi},T_{bi})\right].
```

For vectors with norms above the numerical floor, perfect alignment gives zero loss. Orthogonal vectors contribute one. This objective compares directions, so the predictor can match a target without reproducing its magnitude.

## 4. Regularization and the joint update

The prediction problem admits an unhelpful solution. If every patch maps to the same nonzero vector and the predictor always emits it, the cosine loss is zero. Classification already rewards informative features. I also added the SIGReg regularizer from [LeJEPA](https://arxiv.org/abs/2511.08544) to encourage variation across embeddings. NeuroJEPA retains an exponential moving average (EMA) teacher, so its training procedure differs from the teacher-free LeJEPA recipe.

### SIGReg on full-trial student embeddings

Stack all $N$ valid full-trial student embeddings in a minibatch as rows of $H\in\mathbb R^{N\times2048}$. Draw $J=256$ random directions. For each direction, compare the projected features with a standard normal distribution.

```math
g_j\sim\mathcal N(0,I_{2048}),\quad
u_j=\frac{g_j}{\lVert g_j\rVert_2},\quad
s_{nj}=h_n^\top u_j .
```

The empirical characteristic function describes a one-dimensional distribution through averages of sines and cosines. The standard normal’s characteristic function is real.

```math
\begin{aligned}
\widehat\varphi_j(t)&=\frac1N\sum_{n=1}^{N}
\big[\cos(ts_{nj})+\mathrm{i}\sin(ts_{nj})\big],\\[0pt]
\varphi_0(t)&=\exp(-t^2/2),\\[0pt]
D_j(t)&=\left(\frac1N\sum_n\cos(ts_{nj})-\varphi_0(t)\right)^2
+\left(\frac1N\sum_n\sin(ts_{nj})\right)^2 .
\end{aligned}
```

The code evaluates the weighted squared discrepancy on 17 equally spaced points from 0 to 3. The following trapezoidal sum includes the implementation’s factor of $2N$.

```math
\begin{aligned}
\delta &=3/16,\quad t_k=k\delta,\quad
f_j(t)=D_j(t)\varphi_0(t),\\[0pt]
\mathcal L_{\mathrm{SIGReg}}
&=\frac{2N\delta}{J}\sum_{j=1}^J
\left[\frac{f_j(0)+f_j(3)}{2}+\sum_{k=1}^{15} f_j(t_k)\right].
\end{aligned}
```

### Which parameters learn from which losses?

```math
\begin{aligned}
\mathcal L_{\mathrm{baseline}}&=\mathcal L_{\mathrm{BCE}},\\[0pt]
\mathcal L_{\mathrm{NeuroJEPA}}&=\mathcal L_{\mathrm{BCE}}
+\mathcal L_{\mathrm{JEPA}}+0.01\,\mathcal L_{\mathrm{SIGReg}}.
\end{aligned}
```

| Parameters | BCE | JEPA | SIGReg | Update |
|---|:---:|:---:|:---:|---|
| Student encoder | Yes | Yes | Yes | AdamW |
| Classification head | Yes | No | No | AdamW |
| Masked-patch predictor | No | Yes | No | AdamW |
| Teacher encoder | No | No | No | EMA of the student |

All three loss terms contribute to **one optimizer step**. The student therefore receives a classification gradient from the full trial and a prediction gradient from the masked trial, plus the regularization gradient from the full trial.

```math
\nabla_\theta\mathcal L_{\mathrm{NeuroJEPA}}
=\nabla_\theta\mathcal L_{\mathrm{BCE}}
+\nabla_\theta\mathcal L_{\mathrm{JEPA}}
+0.01\,\nabla_\theta\mathcal L_{\mathrm{SIGReg}}.
```

After each optimizer step, I update the teacher with the new student weights.

```math
\bar\theta_0=\theta_0,\qquad
\bar\theta_{t+1}=0.996\,\bar\theta_t+0.004\,\theta_{t+1}.
```

**At inference, only the student and classification head are needed.** The teacher, predictor, masking and random projections are training machinery. The extra forward passes increase training cost even though the inference architectures match.

## 5. Experimental design

I ran six paired seeds, 42 through 47, for a total of 12 fits. For a given seed, the methods share the pretrained starting weights, classifier initialization, trial order, sensor subsampling and random seed for the full-trial dropout pass. Masking and random projections use separate generators. GPU execution can still introduce numerical variation.

| Setting | Value |
|---|---|
| Optimizer | AdamW, constant learning rate $3\times10^{-5}$ |
| Weight decay and clipping | 0.01 weight decay, global gradient norm capped at 1 |
| Batch size | 8 trials, with a final batch of 2 |
| Common comparison window | 17 epochs × 183 updates = 3,111 updates per fit |
| Precision | BF16 autocast for forward passes, FP32 for SIGReg |
| Channel sampling | Up to 512 pairs without replacement per recording, redrawn each training epoch |
| Validation | Fixed sensor selection, dropout disabled, every validation trial |
| Seed groups | Initial runs 42 to 44, additional runs 45 to 47 |

I chose the shared 17-epoch window **retrospectively**. Only end-of-epoch validation AUROC was eligible for checkpoint selection. For each seed $s$ and method $m$, I took the earliest epoch attaining the maximum.

```math
e^*_{s,m}=\min\underset{e\in\{1,\ldots,17\}}{\arg\max}\;
\mathrm{AUROC}_{\mathrm{val}}(s,m,e).
```

For seeds 42 to 44, I validated after every update throughout baseline training and during the first NeuroJEPA epoch. For later NeuroJEPA epochs and all training for seeds 45 to 47, I validated at updates 10, 20, …, 180 and 183 of each epoch. The aggregate validation plot uses the 323 checks shared by all 12 runs. The extra checks did not enter checkpoint selection.

## 6. Results

### What the score measures

Choose one four-object trial and one two-object trial at random. The area under the receiver operating characteristic curve (AUROC) is the probability that the classifier assigns the higher score to the four-object trial, with half credit for ties. With positive and negative trial sets $\mathcal P$ and $\mathcal N$ and logits $a_i$, the estimate is

```math
\begin{aligned}
w(a,b)&=\mathbf 1[a>b]+\tfrac12\mathbf 1[a=b],\\[0pt]
A&=\frac{\sum_{i\in\mathcal P}\sum_{j\in\mathcal N}w(a_i,a_j)}
{|\mathcal P|\,|\mathcal N|}.
\end{aligned}
```

An AUROC of 0.7313 means about 73 out of 100 such pairs are ranked correctly. Accuracy at a particular decision threshold is a different quantity.

| Seed | Baseline epoch | Baseline AUROC | NeuroJEPA epoch | NeuroJEPA AUROC | Paired gain |
|---:|---:|---:|---:|---:|---:|
| 42 | 10 | 0.6733 | 15 | 0.7691 | +0.0958 |
| 43 | 8 | 0.6935 | 14 | 0.7289 | +0.0353 |
| 44 | 7 | 0.6640 | 5 | 0.6683 | +0.0043 |
| 45 | 4 | 0.6624 | 10 | 0.7335 | +0.0711 |
| 46 | 17 | 0.6797 | 12 | 0.7441 | +0.0644 |
| 47 | 14 | 0.6994 | 15 | 0.7436 | +0.0441 |
| **Mean** | | **0.6787** | | **0.7313** | **+0.0525** |

I computed each gain from unrounded scores, then weighted seeds equally. Rounding the two column means before subtracting changes the last displayed digit.

```math
\Delta_s=A_{s,\mathrm{NeuroJEPA}}-A_{s,\mathrm{baseline}},
\qquad \widehat\Delta=\frac16\sum_{s=42}^{47}\Delta_s\approx 0.05253946
```

The gain varied substantially. Seed 44 improved by just 0.0043, while seed 42 improved by 0.0958. The first three seeds averaged +0.0452 and the second three averaged +0.0599. All six runs per method used the same validation participants.

### When did the runs diverge?

![Six-seed mean validation AUROC and ROC, with training and validation classification losses](figures/all/overview.png)

*The two lower panels show the same classification loss for each method. Training uses a trailing 50-update mean. Validation uses the full split at each shared check. The mean ROC averages sensitivity at common false positive rates.*

The training curves are close by the end, while the validation curves separate. At the selected epochs, mean validation BCE fell from **0.7336 to 0.6456**. It decreased in all six pairs. This gives a second view of the result because BCE penalizes confident errors even when a change in confidence leaves the ranking unchanged.

**Checkpoint sensitivity.** I also compared both methods at the same final epoch of the analysis window. At epoch 17, mean AUROC was 0.6400 for the baseline and 0.7173 for NeuroJEPA, a difference of +0.0773. All six differences remained positive. This descriptive check removes per-run epoch selection from that comparison. It still uses the same validation data and retrospectively chosen window.

[AUROC by seed](figures/all/auroc.png) · [ROC by seed](figures/all/roc.png) · [Classification loss by seed](figures/all/classification.png)

### How much uncertainty comes from the validation cohort?

The sampling unit for this analysis is the **participant**. Six seeds give six estimates on the same 30 people. Counting them as 180 people would ignore that dependence.

For each of 10,000 bootstrap draws, I sampled 30 participants with replacement, carried along all their trials and used the same draw for all 12 fitted models. Let $c_p$ count the appearances of participant $p$, and let $g(i)$ identify the person associated with trial $i$. Define $q_i=c_{g(i)}$.

```math
(c_1,\ldots,c_{30})\sim\mathrm{Multinomial}
\left(30;\tfrac1{30},\ldots,\tfrac1{30}\right).
```

With scores specific to a given seed and method, each resampled AUROC is

```math
A^*_{s,m}=
\frac{\displaystyle\sum_{i\in\mathcal P}\sum_{j\in\mathcal N}
q_iq_j\, w(a_{s,m,i},a_{s,m,j})}
{\displaystyle\left(\sum_{i\in\mathcal P}q_i\right)
\left(\sum_{j\in\mathcal N}q_j\right)} .
```

I then averaged the six **paired differences within each draw**, and took percentiles across draws.

```math
\begin{aligned}
\Delta^*&=\frac16\sum_{s=42}^{47}
(A^*_{s,\mathrm{NeuroJEPA}}-A^*_{s,\mathrm{baseline}}),\\[0pt]
\mathrm{CI}_{95\%}
&=[Q_{0.025}(\Delta^*),Q_{0.975}(\Delta^*)]\\[0pt]
&=[+0.0117,+0.0911].
\end{aligned}
```

The interval describes variation from resampling participants **conditional on the chosen checkpoints**. It excludes uncertainty from retraining, changing seeds, tuning and checkpoint selection. The metric still weights trial pairs equally, so participants with more trials contribute more comparisons.

## 7. What would change the interpretation?

1. **Check for timing shortcuts.** All 296 recordings followed one of two load sequences, $(2,4,4,2,4,2)$ or $(4,2,2,4,2,4)$. Test a classifier using only onset, duration and trial index. Compare it with a classifier using only the valid-patch mask. These controls probe whether timing and padding can reveal the label. Randomized trial order would provide a stronger check.
2. **Match training cost.** The joint method runs the student twice and the teacher once. Compare it against a supervised run allowed the same compute budget.
3. **Estimate generalization once the protocol is fixed.** Freeze preprocessing, loss weights and selection rules before scoring the official test split. Studying recall correctness would require trial-level performance labels.

## Appendix A. Signal processing

### Optical density and hemoglobin concentration

For pair $c$, wavelength $\lambda$ and time $t$, let $I_{tc\lambda}$ be the photon count. A sample is usable only if both wavelengths are finite and strictly positive. Retain pairs with at least two usable samples and a separation between 15 and 40 mm. With source and detector positions $s_c,d_c$ in meters, define the separation in centimeters and the optical density relative to the recording mean.

```math
\begin{aligned}
D_c &=100\lVert d_c-s_c\rVert_2,\\[0pt]
\bar I_{c\lambda}&=\frac{1}{|\mathcal T_c|}\sum_{t\in\mathcal T_c}I_{tc\lambda},\\[0pt]
A_{tc\lambda}&=-\log_{10}(I_{tc\lambda}/\bar I_{c\lambda}).
\end{aligned}
```

Here $\mathcal T_c$ contains the usable sample times. The extinction matrix uses [Prahl’s decadic coefficients](https://omlc.org/spectra/hemoglobin/summary.html) in $\mathrm{M}^{-1}\mathrm{cm}^{-1}$. Rows correspond to 690 and 905 nm. Columns correspond to HbO and HbR. The 905 nm row interpolates between 904 and 906 nm.

```math
E=\begin{bmatrix}
276.00&2051.96\\[0pt]
1207.60&768.62
\end{bmatrix}.
```

The modified Beer–Lambert conversion uses a partial pathlength factor of 6 and reports concentration changes in micromoles per liter.

```math
\begin{bmatrix}
\Delta\mathrm{HbO}_{tc}\\[0pt]
\Delta\mathrm{HbR}_{tc}
\end{bmatrix}
=\frac{10^6}{6D_c}\,E^{-1}
\begin{bmatrix}A_{tc,690}\\A_{tc,905}\end{bmatrix}.
```

The loader checks this conversion against MNE on one well-sampled pair in each recording before normalization.

### Resampling, normalization and geometry

For neighboring acquisition times $t_l,t_r$, interpolate each concentration trace $h$ at $u_k=t_0+k/5$.

```math
\alpha_k=\frac{u_k-t_l}{t_r-t_l},\qquad
h(u_k)=(1-\alpha_k)h(t_l)+\alpha_k h(t_r).
```

Exact samples take precedence. Intervals longer than $1.5/f_{\mathrm{native}}$ remain missing. For each recording and hemoglobin species $s$, let $\Omega_s$ collect the finite time–pair entries **before** trial extraction and channel subsampling.

```math
\begin{aligned}
\mu_s&=\frac{1}{|\Omega_s|}\sum_{\Omega_s}h_{kcs},\\[0pt]
\sigma_s^2&=\frac{1}{|\Omega_s|}\sum_{\Omega_s}(h_{kcs}-\mu_s)^2,\\[0pt]
X_{kcs}&=(h_{kcs}-\mu_s)/\sigma_s.
\end{aligned}
```

This is offline preprocessing. Recording statistics can include later trials. A streaming implementation would require a different normalization protocol.

GeoNIRS receives the centered midpoint and displacement vector of each selected pair. The center excludes padded pairs. The scale is the constant in the pretrained configuration, expressed in meters.

```math
m_c=\tfrac12(s_c+d_c),\qquad
\bar m=\frac1C\sum_{c=1}^C m_c,\qquad
G_c=\frac{[m_c-\bar m\,;\,d_c-s_c]}{0.02546058255683924}.
```

For a patch $i$ with sample indices $\mathcal T_i$, the pair-level and time-level validity rules are

```math
v_{ci}=\mathbf 1\!\left[
\sum_{t\in\mathcal T_i}\mathbf 1[\text{both traces finite at }(c,t)]\ge8\right],
\qquad v_i=\max_c v_{ci}.
```

## Appendix B. Inside GeoNIRS and the predictor

These equations describe the [pinned Braindecode encoder](https://github.com/braindecode/braindecode/blob/32850d0bfb80049a55ed4c7d76c7cbd4947d5cda/braindecode/models/geonirs.py) with the [base configuration](https://huggingface.co/braindecode/geonirs-base-pretrained/blob/12dd709593b035f8510d90fdb4a19df6a1d5a9c8/config.json). For clarity, affine maps below include biases where configured. Write $D$ for dropout, $F$ for a learned affine map, and $\gamma$ for GELU. Different subscripts indicate different maps.

```math
\begin{aligned}
\gamma(x)&=x\Phi(x),\\[0pt]
D_p(x)&=\frac{m\odot x}{1-p},\qquad m_j\sim\mathrm{Bernoulli}(1-p),\\[0pt]
\mathrm{LN}(x)&=a\odot\frac{x-\mathrm{mean}(x)}
{\sqrt{\mathrm{var}(x)+\epsilon}}+b .
\end{aligned}
```

Dropout is the identity in evaluation mode. Layer normalization uses the feature dimension. The temporal encoders, geometry encoder and predictor all use pre-normalized Transformer blocks. For one attention head with key dimension $d_h$ and additive mask $A$ equal to zero at allowed keys and $-\infty$ at excluded keys, the operations are

```math
\begin{aligned}
\mathrm{Attn}(Q,K,V)
&=D\!\left(\mathrm{softmax}\left(\frac{QK^\top}{\sqrt{d_h}}+A\right)\right)V,\\[0pt]
\mathrm{MHA}(U)
&=F_o\!\left(\mathrm{concat}_{j}
\mathrm{Attn}(F_{Q,j}(U),F_{K,j}(U),F_{V,j}(U))\right),\\[0pt]
U'&=U+D\!\left(\mathrm{MHA}(\mathrm{LN}_1(U))\right),\\[0pt]
U''&=U'+D\!\left(F_2\!\left(D\!\left(\gamma(F_1(\mathrm{LN}_2(U')))\right)\right)\right).
\end{aligned}
```

### Temporal and spatial encoding

GeoNIRS zeros missing samples inside the network. For each species $s$ and pair $c$, the ten-sample vector $x^s_{ci}$ becomes a token with a learned time embedding $e^s_i$. Let $\mathcal T_s$ denote the four-layer temporal Transformer including its final normalization.

```math
\begin{aligned}
U^s_{ci}&=v_{ci}\left[\mathrm{LN}(F^s_{\mathrm{patch}}(x^s_{ci}))+e^s_i\right],\\[0pt]
H^s_{ci}&=v_{ci}\mathrm{LN}_{\mathrm{out}}\!
\left(v_{ci}\,[\mathcal T_s(U^s_c)]_i\right).
\end{aligned}
```

Each temporal encoder has width 192, eight heads and feed-forward width 768. A separate one-layer spatial Transformer $\mathcal S$ operates across valid pairs, with width 192, eight heads and feed-forward width 384.

```math
G'_c=\left[\mathcal S\!\left(
\mathrm{LN}(F_{g2}(\gamma(F_{g1}(G))))
\right)\right]_c .
```

### Reducing a variable number of pairs to 16 latent channels

At a fixed time patch, the compressor forms shared keys from the mean of the species embeddings plus geometry. It learns 16 query vectors $L$. For each of eight heads, $d_h=24$. Omitting the patch and head indices, the equations are

```math
\begin{aligned}
L'&=\mathrm{LN}_q(L),\qquad Q=F_q(L'),\\[0pt]
K&=F_k\!\left(\mathrm{LN}_k\!\left(\tfrac12(H^{\mathrm O}+H^{\mathrm R})+G'\right)\right),\\[0pt]
V^s&=F_v(\mathrm{LN}_v(H^s)),\qquad
Y^s=\mathrm{Attn}(Q,K,V^s).
\end{aligned}
```

The two species share attention weights while retaining separate values. Here $\mathrm{FFN}(x)=F_2(D(\gamma(F_1(x))))$ has hidden width 384. After concatenating heads, the compressor applies a residual output block. Invalid time positions are zeroed.

```math
\begin{aligned}
U^s&=\mathrm{LN}_{o}\!\left(L'+F_o(\mathrm{concat}_{j}Y^s_j)\right),\\[0pt]
R^s&=U^s+\mathrm{FFN}(\mathrm{LN}_{f}(U^s)).
\end{aligned}
```

Separate projection stacks reduce each species from 192 to 128 to 96 to 64 features per latent channel. Each block has a learned residual scale $\rho$.

```math
\mathrm{Proj}(r)=F_{\mathrm{skip}}(r)
+\rho F_2\!\left(D\!\left(\gamma(F_1(\mathrm{LN}(r)))\right)\right).
```

Flattening the two projected arrays of size $16\times64$ gives one 2,048-feature embedding per patch. The predictor uses a separate width-128 Transformer. Its four attention heads each have dimension 32.

## Appendix C. Optimization and evaluation details

### One AdamW step

Let $\omega$ contain all trainable weights, excluding the teacher. The gradient is clipped globally before the moment updates. The implementation uses AdamW defaults for the moment coefficients and numerical stabilizer.

```math
\begin{aligned}
g_t&=\nabla_\omega\mathcal L_t,\qquad
\tilde g_t=g_t\min\!\left(1,\frac{1}{\lVert g_t\rVert_2+10^{-6}}\right),\\[0pt]
m_t&=0.9m_{t-1}+0.1\tilde g_t,\\[0pt]
v_t&=0.999v_{t-1}+0.001\tilde g_t^{\,2},\\[0pt]
\hat m_t&=m_t/(1-0.9^t),\qquad \hat v_t=v_t/(1-0.999^t),\\[0pt]
\omega_t&=(1-\eta\lambda)\omega_{t-1}
-\eta\frac{\hat m_t}{\sqrt{\hat v_t}+10^{-8}} .
\end{aligned}
```

Here $m_0=v_0=0$, $\eta=3\times10^{-5}$ and $\lambda=0.01$. All moment operations are elementwise. The EMA teacher update follows this step.

### ROC and plotted losses

For a threshold $\tau$ on the logit, the receiver operating characteristic (ROC) traces the following rates.

```math
\mathrm{TPR}(\tau)=\frac1{|\mathcal P|}\sum_{i\in\mathcal P}\mathbf 1[a_i\ge\tau],
\qquad
\mathrm{FPR}(\tau)=\frac1{|\mathcal N|}\sum_{i\in\mathcal N}\mathbf 1[a_i\ge\tau].
```

At each common false positive rate $x$, the plotted curve averages the six linearly interpolated true positive rates, preserving vertical segments. For each method, the training series averages minibatch BCE over seeds and the last 50 updates. The validation series averages full-split BCE at common update indices.

```math
\begin{aligned}
\overline{\mathrm{TPR}}(x)&=\tfrac16\sum_{s=42}^{47}\mathrm{TPR}_s(x),\\[0pt]
\overline L_{\mathrm{train}}(u)&=\frac1{6\cdot50}
\sum_{s=42}^{47}\sum_{j=0}^{49}L^{\mathrm{batch}}_{s,u-j},\\[0pt]
\overline L_{\mathrm{val}}(u)&=\tfrac16\sum_{s=42}^{47}L^{\mathrm{val}}_{s,u}.
\end{aligned}
```

### Reproducing the analysis

The [experiment snapshot](https://github.com/carpenter-h/NeuroJEPA/tree/3327a75e36c7a61b16dfca6166682e8a74ed207f) pins the implementation used here. From a configured checkout, run `python -m neurojepa.report` to rebuild the plots and tables from aggregate logs. See the [training instructions](https://github.com/carpenter-h/NeuroJEPA/blob/3327a75e36c7a61b16dfca6166682e8a74ed207f/README.md#reproduce) for data preparation and the full runs.

- [Signal processing](https://github.com/carpenter-h/NeuroJEPA/blob/3327a75e36c7a61b16dfca6166682e8a74ed207f/neurojepa/data.py) and [network implementation](https://github.com/carpenter-h/NeuroJEPA/blob/3327a75e36c7a61b16dfca6166682e8a74ed207f/neurojepa/model.py)
- [Training loop](https://github.com/carpenter-h/NeuroJEPA/blob/3327a75e36c7a61b16dfca6166682e8a74ed207f/neurojepa/train.py) and [selection rule](https://github.com/carpenter-h/NeuroJEPA/blob/3327a75e36c7a61b16dfca6166682e8a74ed207f/neurojepa/protocol.py)
- [Selected scores](https://github.com/carpenter-h/NeuroJEPA/blob/3327a75e36c7a61b16dfca6166682e8a74ed207f/results/all/selected.csv), [epoch means](https://github.com/carpenter-h/NeuroJEPA/blob/3327a75e36c7a61b16dfca6166682e8a74ed207f/results/all/mean_auroc.csv) and [bootstrap estimate](https://github.com/carpenter-h/NeuroJEPA/blob/3327a75e36c7a61b16dfca6166682e8a74ed207f/results/all/bootstrap.json)

The [original evaluation](https://github.com/carpenter-h/NeuroJEPA/blob/3327a75e36c7a61b16dfca6166682e8a74ed207f/README.md) reproduced validation AUROC and BCE after reloading all 12 selected checkpoints. Recomputing the participant interval from scratch requires trial-level logits and participant assignments for every fit. The public aggregate files contain the interval and the [bootstrap implementation](https://github.com/carpenter-h/NeuroJEPA/blob/3327a75e36c7a61b16dfca6166682e8a74ed207f/neurojepa/metrics.py), which uses random seed 10.
