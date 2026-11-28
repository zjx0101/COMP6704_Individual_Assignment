"""
visualise_sr.py  –  Show HR / LR / reconstructed images side-by-side.

Usage:
    python -I visualise_sr.py

Saves  ../results/sr_comparison.png
"""

import sys, pathlib
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from skimage import data

CODE_DIR = pathlib.Path(__file__).parent.resolve()
RESULTS_DIR = CODE_DIR.parent / "results"
RESULTS_DIR.mkdir(exist_ok=True)
sys.path.insert(0, str(CODE_DIR))

from sr_problem import SRProblem
from solvers import gradient_descent, conjugate_gradient, lbfgs, adam

SCALE, SIGMA, LAM, NOISE = 2, 1.0, 5e-4, 0.5

hr_gt = data.camera().astype(np.float64)
H, W  = hr_gt.shape
hr_gt = hr_gt[:H - H % SCALE, :W - W % SCALE]

y    = SRProblem.make_lr(hr_gt, scale=SCALE, sigma=SIGMA, noise_std=NOISE)
prob = SRProblem(hr_gt.shape, y, scale=SCALE, sigma=SIGMA, lam=LAM)

results = {
    "GD"     : gradient_descent(prob, max_iter=300, tol=1e-6),
    "CG"     : conjugate_gradient(prob, max_iter=300, tol=1e-6),
    "L-BFGS" : lbfgs(prob, max_iter=300, tol=1e-6),
    "Adam"   : adam(prob, max_iter=2000, tol=1e-6, lr=0.1),
}

def psnr(ref, rec, peak=255.0):
    mse = np.mean((ref - rec)**2)
    return 10 * np.log10(peak**2 / max(mse, 1e-12))

# --- bicubic upsampled LR as naive baseline ---
from skimage.transform import resize
lr_bicubic = resize(y, hr_gt.shape, order=3, anti_aliasing=False) * 1.0

titles = ["HR (ground truth)", "LR (bicubic ×2)"] + list(results.keys())
images = [hr_gt, lr_bicubic] + [
    np.clip(r["x"].reshape(hr_gt.shape), 0, 255) for r in results.values()
]

fig, axes = plt.subplots(2, 3, figsize=(14, 9))
axes = axes.ravel()

for ax, img, title in zip(axes, images, titles):
    ax.imshow(img, cmap="gray", vmin=0, vmax=255)
    if title not in ("HR (ground truth)", "LR (bicubic ×2)"):
        p = psnr(hr_gt, img)
        ax.set_title(f"{title}\nPSNR = {p:.2f} dB", fontsize=11)
    else:
        ax.set_title(title, fontsize=11)
    ax.axis("off")

fig.tight_layout()
fig.savefig(RESULTS_DIR / "sr_comparison.png", dpi=150)
plt.close(fig)
print(f"Saved  {RESULTS_DIR / 'sr_comparison.png'}")
