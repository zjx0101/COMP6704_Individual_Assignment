"""
run_experiments.py  –  Run all solvers and save results + figures.

Usage:
    python -I run_experiments.py

Output (written to ../results/):
    convergence.png  – objective & gradient-norm convergence curves
    psnr_bar.png     – per-method PSNR / SSIM bar chart
    time_bar.png     – wall-clock time comparison
    results.npz      – raw numeric results for reproducibility
"""

import sys, pathlib, time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from skimage import data, metrics, transform

# ---- make sure the code directory is on the path ----
CODE_DIR = pathlib.Path(__file__).parent.resolve()
RESULTS_DIR = CODE_DIR.parent / "results"
RESULTS_DIR.mkdir(exist_ok=True)

sys.path.insert(0, str(CODE_DIR))
from sr_problem import SRProblem
from solvers import gradient_descent, conjugate_gradient, lbfgs, adam

# =====================================================================
# 1.  Dataset preparation
# =====================================================================

SCALE   = 2
SIGMA   = 1.0
LAM     = 5e-4
NOISE   = 0.5
MAX_ITER = 300
TOL      = 1e-6

IMAGES = {
    "astronaut": data.astronaut()[..., 0],   # first channel of RGB
    "camera"   : data.camera(),
    "coins"    : data.coins(),
}

SOLVERS = {
    "GD"     : lambda p: gradient_descent(p, max_iter=MAX_ITER, tol=TOL),
    "CG"     : lambda p: conjugate_gradient(p, max_iter=MAX_ITER, tol=TOL),
    "L-BFGS" : lambda p: lbfgs(p, max_iter=MAX_ITER, tol=TOL),
    "Adam"   : lambda p: adam(p, max_iter=2000,     tol=TOL, lr=0.1),
}

COLORS = {"GD": "#e05c5c", "CG": "#5c8fe0", "L-BFGS": "#5cb85c", "Adam": "#e0a95c"}


def psnr(ref, rec, peak=255.0):
    mse = np.mean((ref.astype(np.float64) - rec)**2)
    return 10 * np.log10(peak**2 / max(mse, 1e-12))


def ssim(ref, rec):
    ref8 = np.clip(ref, 0, 255).astype(np.uint8)
    rec8 = np.clip(rec, 0, 255).astype(np.uint8)
    return metrics.structural_similarity(ref8, rec8, data_range=255)


# =====================================================================
# 2.  Run all experiments
# =====================================================================

all_results = {}   # {img_name: {solver_name: result_dict}}

for img_name, hr_gt in IMAGES.items():
    hr_gt = hr_gt.astype(np.float64)
    H, W = hr_gt.shape
    # crop to even size
    hr_gt = hr_gt[:H - H % SCALE, :W - W % SCALE]
    hr_shape = hr_gt.shape

    y = SRProblem.make_lr(hr_gt, scale=SCALE, sigma=SIGMA, noise_std=NOISE)
    prob = SRProblem(hr_shape, y, scale=SCALE, sigma=SIGMA, lam=LAM)

    all_results[img_name] = {}
    for sname, solver_fn in SOLVERS.items():
        t0 = time.perf_counter()
        res = solver_fn(prob)
        res["wall_total"] = time.perf_counter() - t0

        x_img = np.clip(res["x"].reshape(hr_shape), 0, 255)
        res["psnr"] = psnr(hr_gt, x_img)
        res["ssim"] = ssim(hr_gt, x_img)
        all_results[img_name][sname] = res
        print(f"[{img_name:12s}] {sname:7s}  "
              f"iters={res['iters']:4d}  "
              f"PSNR={res['psnr']:.2f}  "
              f"SSIM={res['ssim']:.4f}  "
              f"time={res['wall_total']:.2f}s")

# =====================================================================
# 3.  Convergence plots  (use first image: "astronaut")
# =====================================================================

fig, axes = plt.subplots(1, 2, figsize=(10, 4))
img_key = "astronaut"

for sname, res in all_results[img_key].items():
    iters = np.arange(1, res["iters"] + 1)
    axes[0].semilogy(iters, res["losses"],  color=COLORS[sname], label=sname, linewidth=1.8)
    axes[1].semilogy(iters, res["grads"],   color=COLORS[sname], label=sname, linewidth=1.8)

for ax, ylabel, title in zip(axes,
        ["Objective f(x)",   r"$\|\nabla f(x)\|_2$"],
        ["Objective vs. Iterations (astronaut)",
         "Gradient Norm vs. Iterations (astronaut)"]):
    ax.set_xlabel("Iteration"); ax.set_ylabel(ylabel)
    ax.set_title(title); ax.legend(); ax.grid(True, which="both", alpha=0.3)

fig.tight_layout()
fig.savefig(RESULTS_DIR / "convergence.png", dpi=150)
plt.close(fig)

# =====================================================================
# 4.  PSNR bar chart (averaged over all images)
# =====================================================================

snames = list(SOLVERS.keys())
avg_psnr = {s: np.mean([all_results[i][s]["psnr"] for i in IMAGES]) for s in snames}
avg_ssim = {s: np.mean([all_results[i][s]["ssim"] for i in IMAGES]) for s in snames}

fig, axes = plt.subplots(1, 2, figsize=(9, 4))
x_pos = np.arange(len(snames))

bars0 = axes[0].bar(x_pos, [avg_psnr[s] for s in snames],
                    color=[COLORS[s] for s in snames], width=0.5)
axes[0].bar_label(bars0, fmt="%.2f", padding=3)
axes[0].set_xticks(x_pos); axes[0].set_xticklabels(snames)
axes[0].set_ylabel("PSNR (dB)"); axes[0].set_title("Average PSNR (3 images)")
axes[0].set_ylim(min(avg_psnr.values()) - 2, max(avg_psnr.values()) + 3)
axes[0].grid(axis="y", alpha=0.3)

bars1 = axes[1].bar(x_pos, [avg_ssim[s] for s in snames],
                    color=[COLORS[s] for s in snames], width=0.5)
axes[1].bar_label(bars1, fmt="%.4f", padding=3)
axes[1].set_xticks(x_pos); axes[1].set_xticklabels(snames)
axes[1].set_ylabel("SSIM"); axes[1].set_title("Average SSIM (3 images)")
axes[1].set_ylim(min(avg_ssim.values()) - 0.05, min(max(avg_ssim.values()) + 0.05, 1.0))
axes[1].grid(axis="y", alpha=0.3)

fig.tight_layout()
fig.savefig(RESULTS_DIR / "psnr_bar.png", dpi=150)
plt.close(fig)

# =====================================================================
# 5.  Time comparison
# =====================================================================

avg_time  = {s: np.mean([all_results[i][s]["wall_total"] for i in IMAGES]) for s in snames}
avg_iters = {s: np.mean([all_results[i][s]["iters"]      for i in IMAGES]) for s in snames}

fig, axes = plt.subplots(1, 2, figsize=(9, 4))

bars2 = axes[0].bar(x_pos, [avg_time[s]  for s in snames],
                    color=[COLORS[s] for s in snames], width=0.5)
axes[0].bar_label(bars2, fmt="%.2fs", padding=3)
axes[0].set_xticks(x_pos); axes[0].set_xticklabels(snames)
axes[0].set_ylabel("Wall-clock time (s)"); axes[0].set_title("Average run time")
axes[0].grid(axis="y", alpha=0.3)

bars3 = axes[1].bar(x_pos, [avg_iters[s] for s in snames],
                    color=[COLORS[s] for s in snames], width=0.5)
axes[1].bar_label(bars3, fmt="%.0f", padding=3)
axes[1].set_xticks(x_pos); axes[1].set_xticklabels(snames)
axes[1].set_ylabel("Iterations"); axes[1].set_title("Average iterations to convergence")
axes[1].grid(axis="y", alpha=0.3)

fig.tight_layout()
fig.savefig(RESULTS_DIR / "time_bar.png", dpi=150)
plt.close(fig)

# =====================================================================
# 6.  Save raw data
# =====================================================================

save_dict = {}
for img_name, solvers_res in all_results.items():
    for sname, res in solvers_res.items():
        prefix = f"{img_name}_{sname}"
        save_dict[f"{prefix}_losses"] = np.array(res["losses"])
        save_dict[f"{prefix}_grads"]  = np.array(res["grads"])
        save_dict[f"{prefix}_times"]  = np.array(res["times"])
        save_dict[f"{prefix}_psnr"]   = res["psnr"]
        save_dict[f"{prefix}_ssim"]   = res["ssim"]
        save_dict[f"{prefix}_wall"]   = res["wall_total"]
        save_dict[f"{prefix}_iters"]  = res["iters"]

np.savez(RESULTS_DIR / "results.npz", **save_dict)
print(f"\nAll figures and results saved to {RESULTS_DIR}/")
