"""
solvers.py  –  GD, Conjugate Gradient, L-BFGS and Adam for the SR problem.

Each solver returns a dict:
    x      : np.ndarray  – final iterate (HR image, flattened)
    losses : list[float] – objective value after each iteration
    grads  : list[float] – ||gradient||_2 after each iteration
    times  : list[float] – wall-clock seconds (cumulative) after each iteration
    iters  : int         – number of iterations taken
"""

import time
import numpy as np
from sr_problem import SRProblem


# ------------------------------------------------------------------ helpers --

def _record(x, prob, t0):
    return prob.objective(x), np.linalg.norm(prob.gradient(x)), time.perf_counter() - t0


# -------------------------------------------------------------------- GD ----

def gradient_descent(prob: SRProblem, *,
                     max_iter: int = 500,
                     tol: float = 1e-6,
                     c1: float = 1e-4,
                     rho: float = 0.5) -> dict:
    """
    Gradient descent with Armijo backtracking line search.

    Rule: accept step  alpha  if
        f(x - alpha * g) <= f(x) - c1 * alpha * ||g||^2
    starting from  alpha_0 = 1 / L_est  and halving until satisfied.
    """
    x = prob.rhs().copy()           # warm start: x = A^T b
    # rough Lipschitz estimate via power iteration (5 steps)
    v = np.random.default_rng(1).standard_normal(prob.n)
    for _ in range(5):
        v = prob.matvec(v); v /= np.linalg.norm(v)
    L_est = float(v @ prob.matvec(v))
    alpha0 = 1.0 / max(L_est, 1e-8)

    losses, grads, times = [], [], []
    t0 = time.perf_counter()

    for _ in range(max_iter):
        g = prob.gradient(x)
        gn = float(np.linalg.norm(g))
        f0 = prob.objective(x)
        losses.append(f0); grads.append(gn)
        times.append(time.perf_counter() - t0)

        if gn < tol:
            break

        # Armijo backtracking
        alpha = alpha0
        for _ in range(50):
            if prob.objective(x - alpha * g) <= f0 - c1 * alpha * gn**2:
                break
            alpha *= rho
        x = x - alpha * g

    return dict(x=x, losses=losses, grads=grads, times=times, iters=len(losses))


# -------------------------------------------------------------------- CG ----

def conjugate_gradient(prob: SRProblem, *,
                       max_iter: int = 500,
                       tol: float = 1e-6) -> dict:
    """
    Linear Conjugate Gradient on the normal equations:
        (A^T A + lambda L) x = A^T b

    Exact line search (denominator p^T H p) since the problem is quadratic.
    """
    b_rhs = prob.rhs()
    x = b_rhs.copy()

    r = b_rhs - prob.matvec(x)     # residual
    p = r.copy()
    rr = float(r @ r)

    losses, grads, times = [], [], []
    t0 = time.perf_counter()

    for _ in range(min(max_iter, prob.n)):
        gn = np.sqrt(rr)
        losses.append(prob.objective(x))
        grads.append(gn)
        times.append(time.perf_counter() - t0)

        if gn < tol:
            break

        Hp = prob.matvec(p)
        alpha = rr / max(float(p @ Hp), 1e-30)
        x = x + alpha * p
        r = r - alpha * Hp
        rr_new = float(r @ r)
        beta = rr_new / max(rr, 1e-30)
        p = r + beta * p
        rr = rr_new

    return dict(x=x, losses=losses, grads=grads, times=times, iters=len(losses))


# ----------------------------------------------------------------- L-BFGS ---

def lbfgs(prob: SRProblem, *,
          max_iter: int = 500,
          tol: float = 1e-6,
          m: int = 10,
          c1: float = 1e-4,
          c2: float = 0.9) -> dict:
    """
    L-BFGS with Wolfe line search (strong Wolfe conditions).

    History length m (default 10).  Initial Hessian H_0 = gamma * I
    with  gamma = s_{k-1}^T y_{k-1} / y_{k-1}^T y_{k-1}  (Nocedal & Wright §7.4).
    """
    x = prob.rhs().copy()
    g = prob.gradient(x)

    s_hist, y_hist, rho_hist = [], [], []  # circular history

    losses, grads, times = [], [], []
    t0 = time.perf_counter()

    def _wolfe_step(x, f, g, d):
        """Zoom-free strong-Wolfe search (bracketing + bisection)."""
        alpha, alpha_max = 1.0, 50.0
        f_prev, alpha_prev = f, 0.0
        dg0 = float(d @ g)
        for i in range(40):
            x_new = x + alpha * d
            f_new = prob.objective(x_new)
            g_new = prob.gradient(x_new)
            if f_new > f + c1 * alpha * dg0 or (i > 0 and f_new >= f_prev):
                alpha = _zoom(x, f, g, d, alpha_prev, alpha, f_prev, f_new, dg0, c1, c2, prob)
                return alpha, prob.objective(x + alpha * d), prob.gradient(x + alpha * d)
            dg_new = float(d @ g_new)
            if abs(dg_new) <= -c2 * dg0:
                return alpha, f_new, g_new
            if dg_new >= 0:
                alpha = _zoom(x, f, g, d, alpha, alpha_prev, f_new, f_prev, dg0, c1, c2, prob)
                return alpha, prob.objective(x + alpha * d), prob.gradient(x + alpha * d)
            f_prev, alpha_prev = f_new, alpha
            alpha = min(2 * alpha, alpha_max)
        return alpha, prob.objective(x + alpha * d), prob.gradient(x + alpha * d)

    for _ in range(max_iter):
        gn = float(np.linalg.norm(g))
        losses.append(prob.objective(x))
        grads.append(gn)
        times.append(time.perf_counter() - t0)

        if gn < tol:
            break

        # two-loop recursion
        q = g.copy()
        alphas = []
        for s, y, rh in zip(reversed(s_hist), reversed(y_hist), reversed(rho_hist)):
            a = rh * float(s @ q)
            alphas.append(a)
            q -= a * y
        # initial scaling
        if s_hist:
            gamma = float(s_hist[-1] @ y_hist[-1]) / max(float(y_hist[-1] @ y_hist[-1]), 1e-30)
        else:
            gamma = 1.0 / max(gn, 1.0)
        r = gamma * q
        for s, y, rh, a in zip(s_hist, y_hist, rho_hist, reversed(alphas)):
            beta = rh * float(y @ r)
            r += s * (a - beta)
        d = -r   # search direction

        f_cur = losses[-1]
        alpha_ok, f_new, g_new = _wolfe_step(x, f_cur, g, d)
        s = alpha_ok * d
        y = g_new - g
        sy = float(s @ y)
        if sy > 1e-10:
            if len(s_hist) == m:
                s_hist.pop(0); y_hist.pop(0); rho_hist.pop(0)
            s_hist.append(s); y_hist.append(y); rho_hist.append(1.0 / sy)

        x = x + s
        g = g_new

    return dict(x=x, losses=losses, grads=grads, times=times, iters=len(losses))


def _zoom(x, f_lo_x, g_lo_x, d, alpha_lo, alpha_hi,
          f_lo, f_hi, dg0, c1, c2, prob):
    """Bisection zoom for strong Wolfe conditions."""
    for _ in range(20):
        alpha = 0.5 * (alpha_lo + alpha_hi)
        x_a = x + alpha * d
        f_a = prob.objective(x_a)
        if f_a > f_lo_x + c1 * alpha * dg0 or f_a >= f_lo:
            alpha_hi = alpha
        else:
            g_a = prob.gradient(x_a)
            dg_a = float(d @ g_a)
            if abs(dg_a) <= -c2 * dg0:
                return alpha
            if dg_a * (alpha_hi - alpha_lo) >= 0:
                alpha_hi = alpha_lo
            alpha_lo = alpha
            f_lo = f_a
    return alpha


# ------------------------------------------------------------------- Adam ---

def adam(prob: SRProblem, *,
         max_iter: int = 1000,
         tol: float = 1e-6,
         lr: float = 1e-1,
         beta1: float = 0.9,
         beta2: float = 0.999,
         eps: float = 1e-8) -> dict:
    """
    Adam optimiser (Kingma & Ba, 2015).

    Included as a first-order gradient method with adaptive per-coordinate
    step sizes; serves as a deep-learning baseline for comparison.
    Zero-initialised intentionally: Adam's adaptive moments accumulate
    large second-moment estimates from early large gradients, which
    stabilises the effective step size.  A warm start near the optimum
    produces near-zero gradients, collapsing v_hat to eps and causing
    effective steps of lr/sqrt(eps) ~ 1e3 that overshoot the solution.
    """
    x = np.zeros(prob.n, dtype=np.float64)   # zero init; see docstring
    m_v = np.zeros_like(x)
    v_v = np.zeros_like(x)

    losses, grads, times = [], [], []
    t0 = time.perf_counter()

    for t in range(1, max_iter + 1):
        g = prob.gradient(x)
        gn = float(np.linalg.norm(g))
        losses.append(prob.objective(x))
        grads.append(gn)
        times.append(time.perf_counter() - t0)

        if gn < tol:
            break

        m_v = beta1 * m_v + (1 - beta1) * g
        v_v = beta2 * v_v + (1 - beta2) * g**2
        m_hat = m_v / (1 - beta1**t)
        v_hat = v_v / (1 - beta2**t)
        x = x - lr * m_hat / (np.sqrt(v_hat) + eps)

    return dict(x=x, losses=losses, grads=grads, times=times, iters=len(losses))
