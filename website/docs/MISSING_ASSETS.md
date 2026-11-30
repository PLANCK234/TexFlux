# Missing or withheld assets

| Wanted by the brief | Status | Consequence on the site |
|---|---|---|
| Model checkpoints | Not distributed (repository policy) | Listed as "not distributed" in Reproduce |
| REDS data / full frame dumps | Not in the repository | Only WebP presentation frames of five clips are shipped |
| Cached optical flows | Not stored | Studio re-computes DIS flow offline in `make_media.py`; nothing shown that needs stored flows |
| Diffusion (DGAF-VSR / STAR) outputs for the studio | Not cached locally in frame form | DGAF-VSR is covered by text and numbers only; STAR appears only in the motivating-pipeline clips |
| Real-world (non-synthetic) degraded videos | `wild_videos/` exists but was excluded for privacy, as in the paper repository | No real-world examples; stated as a limitation |
| User study | Does not exist | Stated as a limitation |
| Confidence intervals for the independent evaluation per metric | Present in `analysis.json` (ci95) but not shown in Table 2 | Table 2 matches the paper; CIs are available in the JSON download |
| Pre-rendered teaser video (Remotion/Manim) | Not produced (tools not installed) | Hero is a live computation instead |
| Error maps against GT in the studio | Not produced | High-band and x–t views are provided; per-pixel error maps could be added to `make_media.py` |
| ffmpeg | Not installed | WebP frame sequences instead of MP4/WebM |
| Author names on the site | Taken from the current `main.tex` (Guofu Tang, Jiaxing Lai, HKUST-GZ); emails deliberately not repeated on the site | — |
