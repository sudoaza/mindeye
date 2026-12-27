# INMORTAL Stage 8.8 — Resolution, information bottleneck and generative reconstruction

**Developer implementation specification**

I've checked the current `stage8_7-f` branch at `10cc81a`, including the updated diffusion implementation, target construction, UBM readout and spatial composition.

The following is my proposed next phase. It can start while F-U finishes, without modifying its training.

The central hypothesis is that **we are asking EEG to recover visual information at a level of detail that exceeds its effective information capacity.** We should determine the optimal visual representation for EEG decoding and let the generative model recover plausible higher-frequency details.

The 128×128 target is a candidate. We will measure whether it is actually optimal.

---

# 1. Objective

Determine independently:

1. What visual resolution is most predictable from EEG?
2. What embedding dimensionality preserves the useful information?
3. How much spatial information should we explicitly predict?
4. Can a single embedding support recognizable reconstruction?
5. Does conditional diffusion reconstruct better images from that embedding?
6. Does the corrected UBM representation improve these results?

We will separate three problems that have previously been trained together.

| Problem               | Responsibility                                    |
| --------------------- | ------------------------------------------------- |
| Signal extraction     | UBM and U correction                              |
| Visual representation | Attentive pooling and global embedding            |
| Image reconstruction  | Conditional latent generation and frozen renderer |

Do not introduce recurrence during this phase. We need to establish the representation that the recurrent system will eventually maintain.

---

# 2. Target architecture

#chatgpt-mermaid-_r_1id_{font-family:-apple-system-body,ui-sans-serif,-apple-system,system-ui,Segoe UI,Helvetica,Apple Color Emoji,Arial,sans-serif,Segoe UI Emoji,Segoe UI Symbol;font-size:16px;fill:rgb(237, 237, 237);}@keyframes edge-animation-frame{from{stroke-dashoffset:0;}}@keyframes dash{to{stroke-dashoffset:0;}}#chatgpt-mermaid-_r_1id_ .edge-animation-slow{stroke-dasharray:9,5!important;stroke-dashoffset:900;animation:dash 50s linear infinite;stroke-linecap:round;}#chatgpt-mermaid-_r_1id_ .edge-animation-fast{stroke-dasharray:9,5!important;stroke-dashoffset:900;animation:dash 20s linear infinite;stroke-linecap:round;}#chatgpt-mermaid-_r_1id_ .error-icon{fill:rgb(48, 48, 48);}#chatgpt-mermaid-_r_1id_ .error-text{fill:rgb(237, 237, 237);stroke:rgb(237, 237, 237);}#chatgpt-mermaid-_r_1id_ .edge-thickness-normal{stroke-width:1px;}#chatgpt-mermaid-_r_1id_ .edge-thickness-thick{stroke-width:3.5px;}#chatgpt-mermaid-_r_1id_ .edge-pattern-solid{stroke-dasharray:0;}#chatgpt-mermaid-_r_1id_ .edge-thickness-invisible{stroke-width:0;fill:none;}#chatgpt-mermaid-_r_1id_ .edge-pattern-dashed{stroke-dasharray:3;}#chatgpt-mermaid-_r_1id_ .edge-pattern-dotted{stroke-dasharray:2;}#chatgpt-mermaid-_r_1id_ .marker{fill:rgb(175, 175, 175);stroke:rgb(175, 175, 175);}#chatgpt-mermaid-_r_1id_ .marker.cross{stroke:rgb(175, 175, 175);}#chatgpt-mermaid-_r_1id_ svg{font-family:-apple-system-body,ui-sans-serif,-apple-system,system-ui,Segoe UI,Helvetica,Apple Color Emoji,Arial,sans-serif,Segoe UI Emoji,Segoe UI Symbol;font-size:16px;}#chatgpt-mermaid-_r_1id_ p{margin:0;}#chatgpt-mermaid-_r_1id_ .label{font-family:-apple-system-body,ui-sans-serif,-apple-system,system-ui,Segoe UI,Helvetica,Apple Color Emoji,Arial,sans-serif,Segoe UI Emoji,Segoe UI Symbol;color:rgb(237, 237, 237);}#chatgpt-mermaid-_r_1id_ .cluster-label text{fill:rgb(237, 237, 237);}#chatgpt-mermaid-_r_1id_ .cluster-label span{color:rgb(237, 237, 237);}#chatgpt-mermaid-_r_1id_ .cluster-label span p{background-color:transparent;}#chatgpt-mermaid-_r_1id_ .label text,#chatgpt-mermaid-_r_1id_ span{fill:rgb(237, 237, 237);color:rgb(237, 237, 237);}#chatgpt-mermaid-_r_1id_ .node rect,#chatgpt-mermaid-_r_1id_ .node circle,#chatgpt-mermaid-_r_1id_ .node ellipse,#chatgpt-mermaid-_r_1id_ .node polygon,#chatgpt-mermaid-_r_1id_ .node path{fill:rgb(9, 23, 44);stroke:rgb(31, 78, 148);stroke-width:1px;}#chatgpt-mermaid-_r_1id_ .rough-node .label text,#chatgpt-mermaid-_r_1id_ .node .label text,#chatgpt-mermaid-_r_1id_ .image-shape .label,#chatgpt-mermaid-_r_1id_ .icon-shape .label{text-anchor:middle;}#chatgpt-mermaid-_r_1id_ .node .katex path{fill:#000;stroke:#000;stroke-width:1px;}#chatgpt-mermaid-_r_1id_ .rough-node .label,#chatgpt-mermaid-_r_1id_ .node .label,#chatgpt-mermaid-_r_1id_ .image-shape .label,#chatgpt-mermaid-_r_1id_ .icon-shape .label{text-align:center;}#chatgpt-mermaid-_r_1id_ .node.clickable{cursor:pointer;}#chatgpt-mermaid-_r_1id_ .root .anchor path{fill:rgb(175, 175, 175)!important;stroke-width:0;stroke:rgb(175, 175, 175);}#chatgpt-mermaid-_r_1id_ .arrowheadPath{fill:rgb(175, 175, 175);}#chatgpt-mermaid-_r_1id_ .edgePath .path{stroke:rgb(175, 175, 175);stroke-width:1px;}#chatgpt-mermaid-_r_1id_ .flowchart-link{stroke:rgb(175, 175, 175);fill:none;}#chatgpt-mermaid-_r_1id_ .edgeLabel{background-color:rgb(0, 0, 0);text-align:center;}#chatgpt-mermaid-_r_1id_ .edgeLabel p{background-color:rgb(0, 0, 0);}#chatgpt-mermaid-_r_1id_ .edgeLabel rect{opacity:0.5;background-color:rgb(0, 0, 0);fill:rgb(0, 0, 0);}#chatgpt-mermaid-_r_1id_ .labelBkg{background-color:rgba(0, 0, 0, 0.5);}#chatgpt-mermaid-_r_1id_ .cluster rect{fill:rgb(48, 48, 48);stroke:rgba(255, 255, 255, 0.15);stroke-width:1px;}#chatgpt-mermaid-_r_1id_ .cluster text{fill:rgb(237, 237, 237);}#chatgpt-mermaid-_r_1id_ .cluster span{color:rgb(237, 237, 237);}#chatgpt-mermaid-_r_1id_ div.mermaidTooltip{position:absolute;text-align:center;max-width:200px;padding:2px;font-family:-apple-system-body,ui-sans-serif,-apple-system,system-ui,Segoe UI,Helvetica,Apple Color Emoji,Arial,sans-serif,Segoe UI Emoji,Segoe UI Symbol;font-size:12px;background:rgb(48, 48, 48);border:1px solid rgba(255, 255, 255, 0.15);border-radius:2px;pointer-events:none;z-index:100;}#chatgpt-mermaid-_r_1id_ .flowchartTitleText{text-anchor:middle;font-size:18px;fill:rgb(237, 237, 237);}#chatgpt-mermaid-_r_1id_ rect.text{fill:none;stroke-width:0;}#chatgpt-mermaid-_r_1id_ .icon-shape,#chatgpt-mermaid-_r_1id_ .image-shape{background-color:rgb(0, 0, 0);text-align:center;}#chatgpt-mermaid-_r_1id_ .icon-shape p,#chatgpt-mermaid-_r_1id_ .image-shape p{background-color:rgb(0, 0, 0);padding:2px;}#chatgpt-mermaid-_r_1id_ .icon-shape .label rect,#chatgpt-mermaid-_r_1id_ .image-shape .label rect{opacity:0.5;background-color:rgb(0, 0, 0);fill:rgb(0, 0, 0);}#chatgpt-mermaid-_r_1id_ .label-icon{display:inline-block;height:1em;overflow:visible;vertical-align:-0.125em;}#chatgpt-mermaid-_r_1id_ .node .label-icon path{fill:currentColor;stroke:revert;stroke-width:revert;}#chatgpt-mermaid-_r_1id_ .node .neo-node{stroke:rgb(31, 78, 148);}#chatgpt-mermaid-_r_1id_ [data-look="neo"].node rect,#chatgpt-mermaid-_r_1id_ [data-look="neo"].cluster rect,#chatgpt-mermaid-_r_1id_ [data-look="neo"].node polygon{stroke:url(#chatgpt-mermaid-_r_1id_-gradient);filter:drop-shadow( 1px 2px 2px rgba(185,185,185,1));}#chatgpt-mermaid-_r_1id_ [data-look="neo"].swimlane.cluster rect{filter:none;}#chatgpt-mermaid-_r_1id_ [data-look="neo"].node path{stroke:url(#chatgpt-mermaid-_r_1id_-gradient);stroke-width:1px;}#chatgpt-mermaid-_r_1id_ [data-look="neo"].node .outer-path{filter:drop-shadow( 1px 2px 2px rgba(185,185,185,1));}#chatgpt-mermaid-_r_1id_ [data-look="neo"].node .neo-line path{stroke:rgb(31, 78, 148);filter:none;}#chatgpt-mermaid-_r_1id_ [data-look="neo"].node circle{stroke:url(#chatgpt-mermaid-_r_1id_-gradient);filter:drop-shadow( 1px 2px 2px rgba(185,185,185,1));}#chatgpt-mermaid-_r_1id_ [data-look="neo"].node circle .state-start{fill:#000000;}#chatgpt-mermaid-_r_1id_ [data-look="neo"].icon-shape .icon{fill:url(#chatgpt-mermaid-_r_1id_-gradient);filter:drop-shadow( 1px 2px 2px rgba(185,185,185,1));}#chatgpt-mermaid-_r_1id_ [data-look="neo"].icon-shape .icon-neo path{stroke:url(#chatgpt-mermaid-_r_1id_-gradient);filter:drop-shadow( 1px 2px 2px rgba(185,185,185,1));}#chatgpt-mermaid-_r_1id_ .node text{font-size:14px;font-weight:600;letter-spacing:normal;fill:rgb(232, 232, 232);}#chatgpt-mermaid-_r_1id_ .edgeLabels text{font-size:13px;font-weight:600;letter-spacing:-0.08px;fill:rgb(232, 232, 232);}#chatgpt-mermaid-_r_1id_ .node tspan[font-weight="normal"],#chatgpt-mermaid-_r_1id_ .edgeLabels tspan[font-weight="normal"]{font-weight:600;}#chatgpt-mermaid-_r_1id_ .edgeLabel .label rect{opacity:1;rx:13px;ry:13px;fill:rgb(19, 19, 19);stroke:rgb(47, 47, 47);stroke-width:1px;}#chatgpt-mermaid-_r_1id_ .node rect,#chatgpt-mermaid-_r_1id_ .node circle,#chatgpt-mermaid-_r_1id_ .node ellipse,#chatgpt-mermaid-_r_1id_ .node polygon,#chatgpt-mermaid-_r_1id_ .node path{fill:rgb(24, 24, 24);stroke:rgba(255, 255, 255, 0.1);stroke-width:1px;}#chatgpt-mermaid-_r_1id_ .node rect{rx:16px;ry:16px;}#chatgpt-mermaid-_r_1id_ .mermaid-decision .label-container{fill:rgb(19, 19, 19);stroke:rgb(47, 47, 47);stroke-dasharray:2px,2px;}#chatgpt-mermaid-_r_1id_ .edgePaths .flowchart-link{stroke:rgb(175, 175, 175);stroke-width:1px;stroke-linecap:round;stroke-linejoin:round;}#chatgpt-mermaid-_r_1id_ .marker{fill:rgb(175, 175, 175);stroke:rgb(175, 175, 175);}#chatgpt-mermaid-_r_1id_ :root{--mermaid-font-family:-apple-system-body,ui-sans-serif,-apple-system,system-ui,Segoe UI,Helvetica,Apple Color Emoji,Arial,sans-serif,Segoe UI Emoji,Segoe UI Symbol;}EEG · 63 × 100Pretrained UBM + LoRAU correctionAttentive poolingSingle visual embeddingGlobal reconstructionSpatial reconstructionLatent compositionConditional diffusionFrozen RAE decoder256 × 256 imageOriginal training imageDownsampleFrozen DINOv2 BaseSupervisionFull-resolution supervision

The eventual recurrent model will maintain the single visual embedding `Z`.

The multiple electrode tokens remain available inside the UBM correction stage. Our recent experiments make a good case for retaining them there.

## 2.1 Preserve existing components

| Component                   | Initial decision                  |
| --------------------------- | --------------------------------- |
| UBM pretrained backbone     | Preserve                          |
| Existing LoRA               | Preserve                          |
| Subject affine              | Freeze                            |
| UBM correction              | Compare corrected and uncorrected |
| Attentive pool              | Preserve                          |
| DINOv2-Base L12             | Primary visual teacher            |
| DINO intermediate layers    | Diagnostic only                   |
| CLIP                        | Evaluation only                   |
| Existing D corrective model | Bypass                            |
| Existing recurrent history  | Disable                           |
| Frozen DiT-DH-XL            | Preserve                          |
| Frozen Base RAE             | Preserve                          |
| Generated image feedback    | Disable                           |

Keep R0 as the production reference throughout the experiment.

---

# 3. Phase A — Construct a multiresolution visual target bank

This phase requires no EEG training.

## 3.1 Resolutions

Generate the following representations of every permitted training image.

| Identifier | Information resolution | Relative pixel count |
| ---------- | ---------------------- | -------------------- |
| R256       | 256×256                | 100%                 |
| R128       | 128×128                | 25%                  |
| R64        | 64×64                  | 6.25%                |
| R32        | 32×32                  | 1.56%                |
| R16        | 16×16                  | 0.39%                |

R16 is a diagnostic lower extreme.

We are changing the amount of visual information supplied to the teacher while keeping its native input geometry constant.

## 3.2 Image preprocessing

Use the existing image-loading implementation from `stage7_1_unified_base.py`.

Start with the exact RGB tensor currently consumed by the existing RAE encoder.

```
import torch
import torch.nn.functional as F


@torch.no_grad()
def resolution_target(
    rgb: torch.Tensor,
    resolution: int,
) -> torch.Tensor:

    assert rgb.ndim == 4
    assert rgb.shape[1:] == (3, 256, 256)
    assert resolution in {16, 32, 64, 128, 256}
    assert torch.isfinite(rgb).all()

    if resolution == 256:
        return rgb

    small = F.interpolate(
        rgb.float(),
        size=(resolution, resolution),
        mode="bicubic",
        align_corners=False,
        antialias=True,
    ).clamp(0, 1)

    restored = F.interpolate(
        small,
        size=(256, 256),
        mode="bicubic",
        align_corners=False,
        antialias=True,
    )

    return restored.clamp(0, 1)
```

Important requirements:

- No additional center crop.
- No JPEG recompression.
- No independently randomized augmentation.
- No resizing from a lower-resolution cached image.
- Always derive every resolution from the original R256 tensor.
- R256 must be an exact identity operation.
- Keep the existing normalization and encoder preprocessing.

The downsample-and-restore operation is intentional. It removes fine visual detail while preserving the number and position of DINO tokens.

Changing the native DINO token count simultaneously would confound two different experiments.

## 3.3 Extract embeddings

Reuse the existing RAE encoder.

```
@torch.inference_mode()
def extract_target(rae, rgb, resolution):
    x = resolution_target(rgb, resolution)

    patches = rae._encode_rgb(x).float()

    assert patches.shape[1:] == (768, 16, 16)

    return patches.flatten(2).transpose(1, 2)
```

Output:

```
[B, 256, 768]
```

Use the same frozen encoder checkpoint for every resolution.

Do not substitute a different Hugging Face DINO checkpoint.

## 3.4 Decompose visual targets

For each resolution \(r\), define:

\[ Y_r \in \mathbb{R}^{256 \times 768} \]

Compute the positional mean using permitted fit images only.

\[ M_r=\mathbb{E}_{i\in train}[Y_{r,i}] \]

Then:

\[ G_r=\operatorname{mean}_{patch}(Y_r-M_r) \]\[ S_r=Y_r-M_r-G_r \]

Where:

- \(G_r\) is the global embedding.
- \(S_r\) is the spatial residual.
- \(M_r\) is the positional mean.

Store the following targets for every image.

| Target        | Shape       |
| ------------- | ----------- |
| Global        | `[768]`     |
| Spatial 2×2   | `[4,768]`   |
| Spatial 4×4   | `[16,768]`  |
| Spatial 8×8   | `[64,768]`  |
| Spatial 16×16 | `[256,768]` |

Use the existing spatial pooling implementation from `stage8_spatial.py`.

Verify numerically that:

\[ Y_r=M_r+G_r+S_r \]

Maximum allowable FP32 reconstruction error:

```
max_abs_error < 1e-5
```

For existing R256 parity, retain the original renderer’s positional mean and normalization. Store any newly estimated means separately and compare both decompositions explicitly.

## 3.5 Storage optimization

Do not permanently store every dense target at every resolution.

For 11,275 images, FP16 storage is approximately:

| Representation | Per resolution |
| -------------- | -------------- |
| Global         | 17 MB          |
| 2×2            | 69 MB          |
| 4×4            | 277 MB         |
| 8×8            | 1.11 GB        |
| 16×16          | 4.43 GB        |

Initially persist globals, 2×2 and 4×4 targets.

Compute denser representations in batches for diagnostics. Persist full-resolution tokens only for the selected generative training task.

Use memory-mapped arrays or sharded tensor files.

Every cache must include:

- Image identity.
- Source image digest.
- Resolution.
- Encoder checkpoint digest.
- Preprocessing version.
- Split digest.
- Centering statistics digest.
- Tensor dimensions and dtype.

---

# 4. Phase B — Visual information audit

Before training anything from EEG, determine what information survives the resolution reduction.

## 4.1 Representation statistics

For every resolution, calculate:

- Global embedding variance.
- Spatial residual variance.
- Mean embedding norm.
- Effective rank.
- Participation ratio.
- Singular value spectrum.
- Explained variance at PCA dimensions 32–768.
- Pairwise cosine similarity.
- Inter-category and intra-category similarity.

Effective rank:

\[ p_i=\frac{\lambda_i}{\sum_j\lambda_j} \]\[ r_{\mathrm{eff}}= \exp\left(-\sum_i p_i\log p_i\right) \]

Participation ratio:

\[ PR=\frac{(\sum_i\lambda_i)^2} {\sum_i\lambda_i^2} \]

Use eigenvalues of the centered feature covariance.

Fit every PCA basis exclusively on training identities.

## 4.2 Cross-resolution retrieval

For each resolution, compare its global embedding against the original R256 embedding gallery.

Measure:

- Pairwise identification.
- Top-1.
- Top-5.
- Top-10.
- Median rank.
- Mean reciprocal rank.

Evaluate both direct native-space comparison and a fit-only linear mapping into R256 space.

This establishes how much image identity survives reduced-detail supervision.

## 4.3 Semantic information

Retain the semantic tasks from earlier experiments as diagnostic probes.

At minimum, where reliable labels and sufficient examples exist:

| Semantic information | Appearance information  |
| -------------------- | ----------------------- |
| Human                | Dominant color          |
| Face                 | Brightness              |
| Animal               | Contrast                |
| Plant                | Edge density            |
| Vehicle              | Texture frequency       |
| Food                 | Object size             |
| Indoor               | Horizontal position     |
| Outdoor              | Vertical position       |
| Animate              | Symmetry                |
| Inanimate            | Center versus periphery |

Use frozen linear classifiers or ridge regression.

Classification metrics:

- Balanced accuracy.
- ROC-AUC.
- Average precision.
- Positive and negative support.

Regression metrics:

- Pearson correlation.
- Spearman correlation.
- Out-of-sample \(R^2\).

These targets must remain evaluation-only initially. Stage 8.6 did not establish that adding them as auxiliary objectives improved reconstruction.

## 4.4 Reconstruction ceiling

This is critical.

For every resolution, reconstruct from the true visual embedding before involving EEG.

Test:

| Condition | Inputs                                |
| --------- | ------------------------------------- |
| Oracle A  | Exact native patch representation     |
| Oracle B  | True global + true 4×4                |
| Oracle C  | True global + true 2×2                |
| Oracle D  | True global + predicted spatial field |
| Oracle E  | True global only                      |

Run both:

- Frozen RAE directly.
- Frozen DiT followed by RAE.

For exact native oracle representations, do not apply the EEG-specific amplification gains.

Evaluate against the original full-resolution image.

Start with 256 randomly selected legal training identities held out from fitting any reconstruction mapper.

Save a grid containing:

```
Original
R256
R128
R64
R32
R16
```

For each resolution show the reduced input, exact reconstruction, global-only reconstruction and generated reconstruction.

**Decision:** remove any resolution whose reconstruction ceiling is already too low for the intended application.

---

# 5. Phase C — EEG predictability audit

This is the most important experiment.

Use cheap linear probes to determine which targets contain the most recoverable information.

## 5.1 EEG feature sources

Compare the following frozen representations.

| ID  | Input                                |
| --- | ------------------------------------ |
| X0  | Raw EEG, flattened                   |
| X1  | Frozen pretrained UBM tokens         |
| X2  | Adapted UBM tokens                   |
| X3  | Existing attentive pool              |
| X4  | Deterministically corrected U tokens |
| X5  | Attentive pool after deterministic U |
| X6  | Diffusion-corrected U tokens         |
| X7  | Attentive pool after diffusion U     |
| X8  | Existing predicted DINO global       |

X6 and X7 depend on completion of F-U.

Use the same rows and same target identities across all available representations.

When the feature source has many dimensions, use a streamed ridge implementation or training-only PCA compression. Report both the original and compressed dimensions.

## 5.2 Critical implementation detail

The current `Student.pooled()` returns multiple queries:

```
[B, Q, 768]
```

Do not accidentally flatten eight queries and describe the result as a single embedding.

Evaluate:

```
q_first = pooled[:, 0]
q_mean = pooled.mean(dim=1)
q_flat = pooled.flatten(1)
```

Also evaluate the actual trained global prediction produced by `Direct.read()`.

When extracting corrected UBM features, respect the conversion between normalized U tokens and native UBM units.

The existing [diffusion solve implementation](https://github.com/sudoaza/mindeye/blob/10cc81a16d39b8f762aa308e93a9818fd091d81f/scripts/stage8_7_diffusion.py#L63) does this through:

```
loop.tokens(u, present)
```

Passing normalized correction-space tensors directly into the pretrained attention head would invalidate the comparison.

## 5.3 Ridge probes

Reuse the existing Stage 7.10 ridge infrastructure.

For each representation \(X\) and visual target \(Y\):

\[ W=(X^\top X+\lambda I)^{-1}X^\top Y \]

Use scaled regularization:

```
relative_alphas = [
    0.001,
    0.01,
    0.1,
    1.0,
    10.0,
    100.0,
]
```

Multiply by the mean diagonal of the standardized feature Gram matrix.

Fit:

- Global target.
- 2×2 spatial target.
- 4×4 spatial target.

Select regularization on inner training folds.

Never select it using the final comparison cohort.

## 5.4 Timing

Use existing causal preprocessing.

| Parameter               | Value                      |
| ----------------------- | -------------------------- |
| Sampling rate           | 200 Hz                     |
| Channels                | 63                         |
| Window                  | 500 ms                     |
| Primary training center | 510 ms                     |
| Training offsets        | 460, 485, 510, 535, 560 ms |
| Sampling probabilities  | .15, .15, .40, .15, .15    |
| Evaluation offsets      | 470, 495, 525, 550 ms      |
| Stress offsets          | 435, 585 ms                |

For NOD:

- Early interval `[375,625)` ms.
- Late interval `[625,900]` ms.
- Explicit 510, 710 and 810 ms panels.
- Identical eligible identities for paired comparisons.

Use non-overlapping training windows for the primary resolution audit.

Generate one deterministic selection of observations per pass, shared by every resolution. Rotate offsets across passes.

Continue to evaluate the existing 100 ms continuous replay separately.

## 5.5 Measurements

For each feature source and resolution:

| Metric                   | Purpose                 |
| ------------------------ | ----------------------- |
| Native target cosine     | Predictability          |
| Native target \(R^2\)    | Recoverable variance    |
| Native pairwise ID       | Identity information    |
| R256 pairwise ID         | Common reference        |
| R256 Top-10              | Stronger identification |
| Spatial cosine           | Recoverable layout      |
| Mirrored layout accuracy | Directional information |
| Semantic classification  | Concept recovery        |
| Appearance correlation   | Physical information    |

A lower-resolution embedding could obtain a higher cosine merely because its targets are more similar.

**The common R256 evaluation is mandatory.**

All comparisons must use training-only centering and the original evaluation galleries.

---

# 6. Phase D — Determine the optimal embedding size

Once Phase C identifies the strongest visual resolutions, reduce the dimensionality of their global embeddings.

Test:

```
embedding_dimensions = [
    32,
    64,
    128,
    256,
    384,
    512,
    768,
]
```

## 6.1 PCA target construction

For the fit-only target covariance, compute:

\[ G_r=U\Sigma V^\top \]

For each dimension \(d\):

\[ Z_{r,d}=(G_r-\mu_r)V_d \]

Train the EEG probe to predict \(Z_{r,d}\).

Decode back into native feature space:

\[ \hat G_r=\hat Z_{r,d}V_d^\top+\mu_r \]

Primary evaluation uses unwhitened PCA.

Also test one shrinkage-whitened variant for the finalists. Avoid unrestricted whitening because very small eigenvalues can amplify noise.

## 6.2 Predicted components versus high-variance components

High visual variance does not necessarily mean high EEG predictability.

For each component, calculate cross-fitted:

- Correlation with EEG prediction.
- Held-out \(R^2\).
- Signal-to-residual variance.
- Stability across participants.

Compare two component selections:

1. Highest visual variance.
2. Highest cross-validated EEG predictability.

Component ranking must be performed inside the training folds.

Evaluate both against the same original full-dimensional targets.

## 6.3 Selection rule

Prefer the smallest embedding satisfying:

- Global pairwise ID lower confidence bound above −0.5 pp relative to the best full-dimensional candidate.
- Top-10 lower bound above −0.5 pp.
- No measurable loss exceeding the predefined spatial and semantic margins.
- Retained reconstruction ceiling.

Do not select 256 dimensions merely because it is convenient.

My initial candidate is 256 or 384 dimensions. The existing evidence is insufficient to fix that choice in advance.

---

# 7. Phase E — Train the compact EEG decoder

Only train neural readouts for the finalists.

Limit the experiment to:

- Existing R256/768 reference.
- Best reduced-resolution target at 768 dimensions.
- Best reduced-resolution target at the selected compact dimension.

This separates the effect of image resolution from embedding compression.

## 7.1 Architecture

```
class CompactVisualHead(nn.Module):
    def __init__(
        self,
        pool,
        output_dim=256,
        hidden_dim=512,
    ):
        super().__init__()

        self.pool = pool

        self.norm = nn.LayerNorm(768)

        self.direct = nn.Linear(
            768,
            output_dim,
        )

        self.residual = nn.Sequential(
            nn.Linear(768, hidden_dim),
            nn.GELU(),
            nn.Dropout(0.10),
            nn.Linear(hidden_dim, output_dim),
        )

        nn.init.zeros_(self.residual[-1].weight)
        nn.init.zeros_(self.residual[-1].bias)

    def forward(self, tokens):
        x = self.pool(tokens)

        if x.ndim == 3:
            assert x.shape[1] == 1
            x = x[:, 0]

        return self.direct(x) + self.residual(
            self.norm(x)
        )
```

This is the compact replacement candidate.

Preserve the existing eight-query model as a separate matched reference. If using the existing multi-query pool inside the candidate, explicitly wrap it with the first-query or mean-query reduction selected in Phase C.

## 7.2 Initialization

- UBM from the existing verified checkpoint.
- LoRA from T or N, depending on dataset.
- U correction from the strongest eligible F-U or deterministic checkpoint.
- Attention initialized from the existing trained pool.
- Direct projection initialized from the fitted ridge coefficients.
- Residual output initialized to zero.
- Fresh AdamW optimizer.
- No inherited optimizer moments.

The initial compact model must reproduce its fitted ridge prediction before gradient training.

Tolerance:

```
max_absolute_difference <= 1e-5
```

## 7.3 Losses

The primary objective is:

\[ L = L_{\mathrm{cos}} +0.25L_{\mathrm{contrastive}} +0.10L_{\mathrm{regression}} \]

### Cosine loss

\[ L_{\mathrm{cos}}= 1-\cos(\hat G,G) \]

Compute in reconstructed native embedding space for PCA candidates.

### Contrastive loss

\[ L_{\mathrm{contrastive}}= -\log \frac{\exp(\cos(\hat G_i,G_i)/\tau)} {\sum_j\exp(\cos(\hat G_i,G_j)/\tau)} \]

Initial temperature:

```
temperature = 0.07
```

Use 128 unique image identities in the gallery, including every positive.

Repeated presentations of the same identity must never become negative examples.

### Regression loss

Use variance-normalized SmoothL1.

```
loss_reg = F.smooth_l1_loss(
    predicted / fit_scale,
    target / fit_scale,
    beta=1.0,
)
```

Estimate a stable scalar RMS or regularized per-component scale exclusively on fitting examples. Apply the same scale to predictions and targets.

### NaN safety

Filter invalid target rows **before** indexing, normalization and loss computation.

```
active = valid & (weights > 0)

if not active.any():
    return None

ids = target_ids[active]

assert (ids >= 0).all()
assert (ids < len(bank)).all()

target = bank[ids]

assert torch.isfinite(target).all()
```

Check negative gallery entries separately.

Do not multiply an already-computed invalid loss by zero.

## 7.4 Training schedule

### E1 — Head adaptation

| Parameter     | Value                   |
| ------------- | ----------------------- |
| Epochs        | 8 maximum               |
| Batch size    | 128 distinct identities |
| Projection LR | 3e-5                    |
| Residual LR   | 1e-4                    |
| Attention LR  | Frozen                  |
| LoRA          | Frozen                  |
| U correction  | Frozen                  |
| Weight decay  | 0.01                    |
| Gradient clip | 1.0                     |
| Warmup        | 5%                      |
| Patience      | 3                       |

### E2 — Attention adaptation

| Parameter     | Value     |
| ------------- | --------- |
| Epochs        | 6 maximum |
| Projection LR | 1e-5      |
| Residual LR   | 3e-5      |
| Attention LR  | 5e-6      |
| LoRA          | Frozen    |
| U correction  | Frozen    |

### E3 — Joint signal adaptation

Run only on the strongest candidate.

| Parameter            | Value     |
| -------------------- | --------- |
| Epochs               | 4 maximum |
| Projection LR        | 3e-6      |
| Residual LR          | 1e-5      |
| Attention LR         | 3e-6      |
| LoRA LR              | 5e-7      |
| U correction LR      | 3e-6      |
| LoRA gradient clip   | 0.25      |
| Global gradient clip | 1.0       |

Use AdamW:

```
betas = (0.9, 0.999)
eps = 1e-8
```

Exclude biases, normalization parameters and learned query vectors from weight decay.

Use seeds:

```
seeds = [33, 34, 35]
```

Start with seed 33. Confirm finalists across all three.

### Adaptive stopping

Monitor each parameter group independently.

- Log relative parameter displacement.
- Log gradient norms and gradient cosines.
- Reduce LR by 0.5 after two stagnant evaluations.
- Freeze a parameter group when its adaptation produces a reproducible guard regression.
- Reevaluate the combined checkpoint after restoring any group.

Every saved checkpoint must contain the optimizer state corresponding to the saved weights.

---

# 8. Phase F — Reconstruct high-resolution latents from a single embedding

This is where I would concentrate the generative work.

The problem becomes:

\[ P(Y_{256}\mid Z_{\mathrm{EEG}}) \]

Where:

- \(Z_{\mathrm{EEG}}\) is a compact, noisy visual representation.
- \(Y_{256}\) is the full visual patch representation.

We have paired training examples available without requiring an EEG recording for every generative training step.

## 8.1 Deterministic baseline

First fit:

\[ \hat G_{256}=W_gZ+b_g \]\[ \hat S_{256}=W_sZ+b_s \]

Spatial outputs should use the existing 15 non-DC DCT modes for 4×4.

Also test a 2×2 version with three non-DC modes.

Use the repository's existing spatial basis and interpolation functions wherever possible.

The resulting latent is:

\[ A=M_{256}+\hat G_{256} +\operatorname{Upsample}(\hat S_{256}) \]

This is the deterministic anchor.

Every generative model must be compared against this anchor using identical downstream rendering.

## 8.2 Conditional residual diffusion

Avoid generating all visual information from unconditional noise.

Train the model to predict the residual between the deterministic reconstruction and the true visual representation.

\[ R=Y_{256}-A \]

Normalize residuals using fit-only statistics.

Initially use a compressed output representation:

- One global token.
- Fifteen spatial DCT tokens.
- 768 dimensions per token.

Total:

```
[B, 16, 768]
```

This matches the existing Stage 8 DINO representation geometry.

A later dense refinement can expand to 256 patch tokens if the coarse version establishes value.

## 8.3 Diffusion architecture

| Parameter          | Initial value             |
| ------------------ | ------------------------- |
| Input tokens       | 16                        |
| Input dimension    | 768                       |
| Internal dimension | 384                       |
| Transformer blocks | 4                         |
| Attention heads    | 6                         |
| Head dimension     | 64                        |
| MLP expansion      | 4×                        |
| Dropout            | 0.05                      |
| Time embedding     | 128                       |
| Conditioning       | AdaLN-Zero                |
| Training objective | Conditional flow matching |
| Inference steps    | 4                         |
| Alternative steps  | 2, 8                      |

Condition on:

- Compact predicted embedding.
- Deterministic anchor.
- Estimated EEG prediction quality, when available.

The model does not receive:

- Ground-truth representation as conditioning.
- True image identity.
- True stimulus category.
- Future EEG.
- Generated images from previous ticks.

With a single conditioning embedding, use adaptive normalization or feature modulation. Cross-attention to one key/value token alone has a trivial softmax and cannot perform meaningful attention-based selection.

## 8.4 Flow-matching formulation

For clean standardized residual \(R\):

\[ \epsilon\sim\mathcal N(0,I) \]\[ x_t=(1-t)\epsilon+tR \]\[ v^*=R-\epsilon \]

Train:

\[ v_\theta(x_t,t,Z,A)\approx v^* \]

Use independent noise and time values per example.

```
def flow_loss(model, residual, condition, anchor):
    batch = residual.shape[0]

    noise = torch.randn_like(residual)

    t = torch.rand(
        batch,
        device=residual.device,
        dtype=torch.float32,
    )

    pure_noise = torch.rand_like(t) < 0.25
    t = torch.where(pure_noise, 0.0, t)

    time = t[:, None, None]

    x_t = (1.0 - time) * noise + time * residual

    target_velocity = residual - noise

    velocity = model(
        x_t,
        t,
        condition,
        anchor,
    )

    error = (
        velocity.float() - target_velocity.float()
    ).square()

    global_loss = error[:, 0].mean()
    spatial_loss = error[:, 1:].mean()

    return 0.5 * global_loss + 0.5 * spatial_loss
```

This is a new velocity-prediction experiment. Keep it separately versioned from the existing endpoint-prediction implementation.

### Inference

```
@torch.inference_mode()
def sample_flow(
    model,
    condition,
    anchor,
    generator,
    steps=4,
):
    x = torch.randn(
        anchor.shape,
        device=anchor.device,
        dtype=anchor.dtype,
        generator=generator,
    )

    for k in range(steps):
        t = torch.full(
            (len(x),),
            k / steps,
            device=x.device,
            dtype=torch.float32,
        )

        velocity = model(
            x,
            t,
            condition,
            anchor,
        )

        x = x + velocity / steps

    return x
```

Start with Euler integration because it is cheap and easy to verify.

Evaluate Heun integration separately at a matched number of network evaluations.

## 8.5 Training curriculum

This is the most important change from our previous diffusion experiments.

### F1 — Learn visual reconstruction

Train exclusively on permitted image pairs.

```
True reduced-resolution embedding
                ↓
Conditional generative model
                ↓
True full-resolution representation
```

| Parameter     | Value              |
| ------------- | ------------------ |
| Epochs        | 20 maximum         |
| LR            | 2e-4               |
| Batch         | 128                |
| AdamW decay   | 0.01               |
| Warmup        | 5%                 |
| Gradient clip | 1.0                |
| EMA weights   | 0.999              |
| Primary loss  | Flow matching only |

Do not include identification loss during this first stage.

We need to establish that the generative model actually learns the conditional distribution.

### F2 — Adapt to realistic EEG errors

Use out-of-fold EEG predictions rather than exclusively adding arbitrary Gaussian noise to clean embeddings.

| Training condition                 | Fraction |
| ---------------------------------- | -------- |
| Real out-of-fold EEG predictions   | 70%      |
| Reduced-resolution true embeddings | 15%      |
| Empirically corrupted embeddings   | 15%      |

Empirical corruption must be estimated on training folds and preserve the measured prediction scale, correlation structure and subject-dependent error.

Do not reuse the same residual donor across training and evaluation.

| Parameter      | Value         |
| -------------- | ------------- |
| Epochs         | 10 maximum    |
| LR             | 5e-5          |
| Batch          | 128           |
| Early stopping | 3 evaluations |

### F3 — Match actual inference

Train through the short inference rollout starting from pure noise.

\[ L = L_{\mathrm{flow}} +0.25L_{\mathrm{rollout}} +0.05L_{\mathrm{identity}} \]

Where:

- Flow loss trains the generative path.
- Rollout loss measures the final sampled representation.
- Identity loss measures agreement with the correct visual target.

The coefficients are proposed initialization values.

Apply an explicit gradient constraint:

\[ \|g_{\mathrm{aux}}\|\leq0.5\|g_{\mathrm{flow}}\| \]

Measure this on shared diffusion parameters before optimizer clipping.

If the primary gradient is absent, skip auxiliary updates until the issue is diagnosed.

This directly addresses the previously observed 150–470× gradient imbalance.

---

# 9. Required diffusion controls

Do not evaluate diffusion solely against the original EEG prediction.

| Arm                                      | Purpose                            |
| ---------------------------------------- | ---------------------------------- |
| A — Existing R0                          | Protected image reference          |
| B — Existing best direct model           | EEG reference                      |
| C — Compact deterministic ridge          | Effect of target reduction         |
| D — Deterministic neural mapper          | Effect of added nonlinear capacity |
| E — Conditional diffusion                | Effect of generative training      |
| F — Diffusion with shuffled conditioning | Dependence on EEG evidence         |
| G — Diffusion without conditioning       | Visual prior alone                 |
| H — Ground-truth compact embedding       | Reconstruction ceiling             |

The deterministic neural mapper must have matched hidden width, depth, comparable parameter count and training exposure.

For each stochastic candidate, evaluate eight predefined noise draws.

Report:

- Mean identification across draws.
- Standard deviation.
- Worst and best draw for diagnostics.
- Inter-draw image similarity.
- Conditional dependence.

Never select the best draw using the target image for the main result.

## 9.1 Validate actual denoising

For each noise level:

```
noise_levels = [
    0.0,
    0.1,
    0.25,
    0.5,
    0.75,
    0.9,
    1.0,
]
```

Here `t=0` is pure noise and `t=1` is the clean endpoint.

Measure:

- Residual prediction error.
- Velocity prediction error.
- Global cosine.
- Spatial cosine.
- Pairwise ID.
- Dependence on the correct condition.

Separately evaluate the complete inference trajectory:

```
Noise → Step 1 → Step 2 → Step 3 → Step 4
```

A model that reconstructs almost-clean inputs but fails from pure noise has not established useful generative reconstruction.

## 9.2 Avoid double diffusion

The existing frozen DiT already performs generative refinement.

Evaluate the selected conditional model with:

| Conditional diffusion | Frozen DiT |
| --------------------- | ---------- |
| Off                   | Off        |
| Off                   | On         |
| On                    | Off        |
| On                    | On         |

Select using independent image metrics and visual fidelity.

Two consecutive diffusion models could introduce unnecessary stochasticity or overwrite useful EEG information.

---

# 10. Phase G — Image evaluation

All final image comparisons must use the original R256 ground truth, regardless of the resolution used during training.

## 10.1 Metrics

| Group                | Metrics                                       |
| -------------------- | --------------------------------------------- |
| Identification       | ConvNeXt pairwise, DINO pairwise              |
| Retrieval            | Top-1, Top-5, Top-10, median rank             |
| Semantic             | Concept ID, open-set concept Top-5            |
| Spatial              | 4×4 layout, 8×8 layout, mirror discrimination |
| Appearance           | RGB correlation, luminance, edge energy       |
| Perceptual           | LPIPS, SSIM, pixel correlation                |
| Diversity            | Inter-image variance, effective rank          |
| Generative stability | Variation between noise draws                 |
| Human                | Blind two-alternative recognition             |

Generate comparison grids with the same identities across all candidates.

Each row should contain:

1. Original image.
2. Reduced visual target.
3. R0 reconstruction.
4. Best existing direct reconstruction.
5. Compact deterministic reconstruction.
6. Conditional diffusion reconstruction.
7. Conditional diffusion plus frozen DiT.
8. Oracle compact embedding reconstruction.

Include randomly selected examples, worst-performing examples and median-performing examples.

Do not restrict review grids to successful reconstructions.

---

# 11. Statistical protocol

Maintain the Stage 8.7 isolation rules.

- No sealed data.
- No sub-03.
- No new outer development access before locking.
- No identity overlap between fit and evaluation.
- No overlapping physical EEG samples across experimental roles.
- No normalization statistics derived from protected intervals.
- No target-dependent selection of inference noise.
- No reuse of held EEG predictions as training conditions.

Use 5,000 paired bootstrap draws clustered by identity.

Keep repeated presentations, subjects, clock phases and model predictions paired.

Report separately:

- Each participant.
- Each training seed.
- Macro average.
- Confidence intervals.
- Number of independent images.
- Number of recordings.
- Number of EEG windows.
- Actual training exposure.

Use Holm correction across the predefined alternative resolution comparisons.

Existing T, N and E86 descendants retain their documented ancestry caveats. Use these for research and candidate selection. A confirmation experiment requires a clean lineage.

---

# 12. Promotion criteria

These are proposed thresholds to lock before running the comparisons.

## 12.1 Reduced-resolution target

Promote a reduced-resolution target if either:

- Common-space identification improves by at least 1 pp with lower confidence bound above zero.
- Identification is non-inferior within 0.5 pp and the representation requires at least 50% fewer predicted dimensions.

Additionally require:

- No substantial semantic degradation.
- Spatial layout lower bound above −0.01.
- Preserved reconstruction ceiling within the predeclared margin.

## 12.2 Diffusion

Promote the new conditional diffusion if:

- It beats the matched deterministic mapper by at least 1 pp in rendered ConvNeXt identification.
- The corrected lower confidence bound is positive.
- Correct conditioning beats shuffled conditioning.
- It preserves layout and diversity.
- It operates within the intended latency budget.

## 12.3 Production image model

Keep the existing Stage 8.6 guards against R0.

| Metric              | Requirement                       |
| ------------------- | --------------------------------- |
| Off-center ConvNeXt | ≥+1 pp, lower bound >0            |
| Aligned ConvNeXt    | Lower bound >−1 pp                |
| DINO Top-10         | Lower bound >−1 pp                |
| Luminance layout    | Lower bound >−0.01                |
| Diversity           | >90% of reference                 |
| Subject consistency | Both positive on primary endpoint |

Human recognizability remains a separate required report before claiming recognizable reconstruction.

---

# 13. Implementation structure

Create branch:

```
stage8_8-resolution
```

Base it on the latest verified Stage 8.7 implementation.

Do not overwrite existing experiment directories.

```
configs/
    stage8_8.json

src/mindseye/
    stage8_8_targets.py
    stage8_8_geometry.py
    stage8_8_probes.py
    stage8_8_compact.py
    stage8_8_flow.py
    stage8_8_training.py
    stage8_8_evaluation.py

scripts/
    stage8_8.py
    stage8_8_report.py
    audit_stage8_8.py

tests/
    test_stage8_8_targets.py
    test_stage8_8_geometry.py
    test_stage8_8_probes.py
    test_stage8_8_compact.py
    test_stage8_8_flow.py
    test_stage8_8_isolation.py
    test_stage8_8_restart.py

docs/
    STAGE8_8.md
    assets/stage8_8/
```

Reuse existing implementations for:

- Dataset inventory.
- EEG filtering.
- Window extraction.
- Split construction.
- Subject affine mapping.
- UBM token extraction.
- DINO decomposition.
- Spatial DCT.
- Ridge fitting.
- Bootstrap evaluation.
- Frozen rendering.

Avoid implementing another parallel evaluation framework.

---

# 14. Initial configuration

```
{
  "stage": "8.8",
  "seeds": [33, 34, 35],
  "stream": {
    "sample_rate": 200,
    "channels": 63,
    "window_ms": 500,
    "stride_ms": 100,
    "train_offsets_ms": [460, 485, 510, 535, 560],
    "train_probabilities": [0.15, 0.15, 0.4, 0.15, 0.15],
    "eval_offsets_ms": [470, 495, 525, 550],
    "aligned_ms": 510,
    "stress_offsets_ms": [435, 585]
  },
  "targets": {
    "resolutions": [256, 128, 64, 32, 16],
    "teacher": "existing_rae_dinov2_base",
    "layer": 12,
    "native_embedding_dim": 768,
    "spatial_grids": [2, 4, 8, 16],
    "antialias": true,
    "resize": "bicubic",
    "pca_dimensions": [32, 64, 128, 256, 384, 512, 768]
  },
  "probe": {
    "relative_alphas": [
      0.001, 0.01, 0.1, 1.0, 10.0, 100.0
    ],
    "training_only_pca": true,
    "cross_fitted_predictions": true,
    "nonoverlapping_primary": true
  },
  "compact": {
    "initial_dimension": 256,
    "hidden_dimension": 512,
    "dropout": 0.1,
    "temperature": 0.07,
    "cosine_weight": 1.0,
    "contrastive_weight": 0.25,
    "regression_weight": 0.1,
    "batch_size": 128,
    "weight_decay": 0.01,
    "warmup_fraction": 0.05,
    "epochs": [8, 6, 4]
  },
  "flow": {
    "tokens": 16,
    "token_dimension": 768,
    "hidden_dimension": 384,
    "heads": 6,
    "blocks": 4,
    "mlp_ratio": 4,
    "time_dimension": 128,
    "dropout": 0.05,
    "objective": "velocity",
    "pure_noise_fraction": 0.25,
    "inference_steps": 4,
    "ema": 0.999,
    "visual_pretraining_epochs": 20,
    "eeg_adaptation_epochs": 10,
    "rollout_epochs": 4,
    "pretraining_lr": 0.0002,
    "adaptation_lr": 0.00005,
    "rollout_lr": 0.00001,
    "auxiliary_gradient_ratio_cap": 0.5
  },
  "evaluation": {
    "bootstrap_draws": 5000,
    "noise_draws": 8,
    "paired_by_identity": true,
    "reference": "R0",
    "common_target": "R256",
    "sealed_access": false,
    "sub03_access": false,
    "outer_access": false
  }
}
```

---

# 15. Execution order

Implement the runner with independently resumable phases.

```
python scripts/stage8_8.py --phase A --smoke
python scripts/stage8_8.py --phase A

python scripts/stage8_8.py --phase B
python scripts/stage8_8.py --phase C

python scripts/stage8_8.py --phase D

python scripts/stage8_8.py --phase E --seed 33

python scripts/stage8_8.py --phase F1 --seed 33
python scripts/stage8_8.py --phase F2 --seed 33
python scripts/stage8_8.py --phase F3 --seed 33

python scripts/stage8_8.py --phase G
python scripts/stage8_8_report.py
```

Every phase must:

- Validate its parent artifacts.
- Log exact effective configuration.
- Estimate storage before allocating.
- Save intermediate results incrementally.
- Support restart.
- Record GPU memory, wall time and projected completion.
- Preserve best and last checkpoints separately.
- Avoid automatic deletion of previous artifacts.

Run the full test suite on the pod rather than the developer workstation, respecting the previously documented memory limitation.

---

# 16. Required tests

Before launching full neural training:

1. R256 reproduces the original RGB input exactly.
2. R256 reproduces existing DINO targets within numerical tolerance.
3. Downsampling reduces high-frequency energy on controlled synthetic patterns.
4. No accidental center crop or interpolation mismatch.
5. Global and spatial decomposition reconstructs original tokens.
6. Spatial residual has zero positional mean.
7. PCA-768 reconstructs centered native targets.
8. PCA fit excludes all evaluation images.
9. Ridge predictions match the initialized neural head.
10. Corrected UBM tokens enter the readout in native units.
11. Missing-channel masks are preserved.
12. NaN-containing protected targets cannot contaminate gradients.
13. Duplicate image identities cannot become false negatives.
14. Training and evaluation noise are independent.
15. Pure-noise rollout cannot access the true visual target.
16. Flow velocity sign and integration direction are correct.
17. Gradient balancing works under extreme loss imbalance.
18. Repeated evaluation with fixed seeds reproduces results.
19. Restart restores optimizer, EMA and sampler state.
20. All candidate resolutions are evaluated against identical R256 references.

---

# 17. Deliverables and first decision

The first report must be produced **after Phases A–D**, before committing to expensive generative training.

I want four primary figures:

1. **Visual information versus resolution.**
2. **EEG predictability versus resolution.**
3. **Identification versus embedding dimension.**
4. **Reconstruction ceiling versus resolution and spatial representation.**

And one decision table:

| Resolution | Dimensions | EEG ID | R256 ID | Spatial cosine | Oracle image ID | Predicted image ID |
| ---------- | ---------- | ------ | ------- | -------------- | --------------- | ------------------ |
| 256        | 768        |        |         |                |                 |                    |
| 128        | 768        |        |         |                |                 |                    |
| 64         | 768        |        |         |                |                 |                    |
| 32         | 768        |        |         |                |                 |                    |
| 16         | 768        |        |         |                |                 |                    |

Fill in the compact candidates after the dimensionality sweep.

## My architectural expectation

My preferred eventual INMORTAL architecture is:

| Level                    | Representation                    | Mechanism                       |
| ------------------------ | --------------------------------- | ------------------------------- |
| Sensory                  | 63 × 768 UBM tokens               | Learned correction or diffusion |
| Perceptual               | 256–768 dimensions                | Attentive pooling               |
| Persistent visual memory | One 256–768-dimensional embedding | JEPA-style predictive update    |
| Generative               | 16 × 768 latent tokens            | Conditional residual diffusion  |
| Rendering                | 16×16 × 768 patches               | Frozen DiT and RAE              |
| Output                   | 256×256 RGB                       | Continuous reconstruction       |

The key research direction is to **reduce the complexity of what we demand from EEG while preserving the expressive capacity of the image generator**.

If R64 or R128 gives us a significantly more predictable representation, I would happily sacrifice fine detail in the EEG target and reconstruct that detail generatively. The goal is to recover recognizable visual content first, then improve fidelity.