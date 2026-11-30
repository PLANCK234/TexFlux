# RDG on phone videos: predictions written before inference (no ground truth)

Written before inference (2026-11-27). The hash was recorded beforehand (archived, not part of this release); the file was not changed
afterwards. The phone videos themselves are not distributed.

## Setup

- **Data:** two self-recorded clips, day and night, 32 frames each, real 320×180 centre crops, ×4.
- **Methods:**
  - fine-tuned EDVR-V (`ft_edvr_v.pt`)
  - fine-tuned Real-ESRGAN (seed 0, `ft_rrdb.pt`)
  - RDG-CV (`ft_rdgv_s0.pt`, input: the EDVR-V result re-sampled with `redegrade.py`)
  - RDG-CV-T (`eval_wild.py --fuse rdgcvt=ftedvrv,rdgcv,4,1.25,0.5`)
  - All parameters as in validation 3, not adjusted.
- **Metrics:** the three no-reference metrics of `eval_wild.py`:
  - **sharpness** (Laplacian energy);
  - **warping error** under the input's own flow;
  - **LR consistency**: PSNR between the output downscaled to LR and the input.

## Predictions (judged per clip; a prediction holds only if it holds on both clips)

- **P1:** RDG-CV-T has a lower warping error than the fine-tuned Real-ESRGAN.
- **P2:** RDG-CV-T has a higher LR consistency than the fine-tuned Real-ESRGAN.
- **P3:** RDG-CV-T is sharper than the fine-tuned EDVR-V.

## Limits of interpretation

- Only two clips, no statistical test.
- Higher sharpness does not mean truthful detail; it may be invented texture.
- Warping error rises with sharpness, so P1 and P3 pull against each other — this is what the test probes.
- The result is only side evidence next to the REDS results; visual judgement uses side-by-side figures.

**Outcome:** P2 and P3 held; P1 held by day but failed at night (warp 1.91 vs. 1.74).
