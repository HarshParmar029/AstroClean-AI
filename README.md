<h1 align="center">AstroClean AI</h1>
<p align="center"><b>One-click cleaning for night-sky photos, with a trust report that proves nothing was invented.</b></p>
<p align="center">
  <img alt="Python" src="https://img.shields.io/badge/python-3.10%2B-blue">
  <img alt="License" src="https://img.shields.io/badge/license-MIT-green">
  <img alt="Tests" src="https://img.shields.io/badge/tests-4%20passing-brightgreen">
  <img alt="Cosmothon" src="https://img.shields.io/badge/Cosmothon-2026%20Problem%2003-purple">
</p>

Built by **Team HMonster'z** for **Cosmothon 2026** (Cosmino x astronomy hackathon), Problem 03: *AI model for astrophotography post-processing and calibration*.
Author: **Harsh Parmar**, B.Tech ICT (Semester 3), Marwadi University, Rajkot.

| Before | After | Change check: abs(After - True sky) |
|:---:|:---:|:---:|
| ![before](images/raw.png) | ![after](images/after.png) | ![check](images/resid.png) |

*Synthetic test frame with known ground truth: sky glow, grain, hot pixels and a satellite trail added on purpose.*

## Why this exists
A beginner photographing Orion from a city rooftop gets an orange sky, grainy stars and a satellite streak. Fixing that by hand takes hours in tools that need skill. AstroClean does it in one run, and tells you what it changed.

## How it works
```mermaid
flowchart LR
    A[Raw photo + dark / flat] --> B[1 Calibrate]
    B --> C[2 Remove satellite trail]
    C --> D[3 Flatten sky glow]
    D --> E[4 Denoise, stars protected]
    E --> F[Clean image]
    E --> G[Trust report]
```

| Stage | Method | Formula |
|---|---|---|
| 1 Calibrate | dark and flat correction | `C = (L - D) / F'`, `F' = (F - D) / mean(F - D)` |
| 2 Remove trail | Hough line detection, fill from nearby sky | `rho = x cos(theta) + y sin(theta)` |
| 3 Flatten glow | sigma-clipped polynomial surface fit | `B(x,y) = sum a_ij x^i y^j`, `I' = I - B` |
| 4 Denoise | wavelet shrinkage (BayesShrink), stars bypass | `w' = sign(w) * max(abs(w) - T, 0)` |

Noise also falls as the square root of the number of stacked frames, which is why one denoised frame can match many stacked ones.

## How we check it does not invent detail
1. **Star-protect mask:** detected stars skip the denoiser, so it cannot repaint them.
2. **Residual map:** `abs(output - reference)` should show only noise, never new objects.
3. **Trust report:** star flux kept and number of new stars added, printed on every run.

## Results
Test: synthetic 480x480 frame with known ground truth.

| Metric | Before | After |
|---|---|---|
| PSNR | 22.3 dB | 35.5 dB |
| SSIM | 0.24 | 0.90 |
| Noise RMS | 0.098 | 0.015 (6.5x lower) |
| New stars added | - | 0 |

Real terminal output: [docs/sample_output.txt](docs/sample_output.txt). Full slides: [docs/AstroClean_AI_slides.pdf](docs/AstroClean_AI_slides.pdf).

> Honest note: these numbers come from a synthetic frame. Results on the Cosmothon dataset and real DSLR frames are the next step (see Roadmap).

## Quick start
```bash
git clone https://github.com/HarshParmar029/AstroClean-AI.git
cd AstroClean-AI
pip install -r requirements.txt
python run_demo.py        # builds a test sky, runs the pipeline, prints the trust report
python -m pytest -q       # 4 tests
```

Use it on your own arrays:
```python
from astroclean import astroclean
result = astroclean(light, master_dark, master_flat)   # 2D float arrays scaled 0..1
clean, report = result['out'], result['trust']
```

## Project structure
```
AstroClean-AI/
  astroclean.py        # the 5 stage functions (calibrate, remove_trail, flatten_glow, denoise, trust_report)
  run_demo.py          # synthetic sky generator + demo run + metrics
  tests/               # pytest checks for each stage
  docs/                # slides (PDF) and sample terminal output
  images/              # before / after / stage images
  requirements.txt
```

## Runs on cheap hardware
No GPU. Measured on a plain CPU: about 0.7 s for 0.2 MP, 2.9 s for 0.9 MP, 11.6 s for 3.7 MP. Works with any camera that gives an image: DSLR, astro camera, small telescope, and phone photos as a bonus.

## Roadmap
- [ ] Run on the Cosmothon dataset and real DSLR frames, report real numbers
- [ ] Read FITS (astropy) and RAW (rawpy) files directly
- [ ] Small U-Net denoiser trained on pairs of real frames of the same sky (no clean target to hallucinate from)
- [ ] Streamlit app with before/after slider
- [ ] Phone-photo mode and tiled processing for large frames

## Team
**HMonster'z** | Harsh Parmar | Marwadi University, Rajkot, Gujarat

## License
MIT. See [LICENSE](LICENSE).
