"""
sr_problem.py  –  Super-resolution as an unconstrained quadratic optimisation.

Problem:
    min_x  f(x) = (1/2) ||A x - b||^2  +  (lambda/2) x^T L x

where
    A      : degradation operator  (Gaussian blur + downsampling)
    b      : observed LR image (vectorised)
    L      : graph Laplacian of the image grid  ( = D_h^T D_h + D_v^T D_v )
    lambda : regularisation strength

Gradient:  grad f(x) = A^T (A x - b)  +  lambda * L x
Hessian :  H         = A^T A           +  lambda * L        (constant -> quadratic)
"""

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.signal import convolve2d


# ---------------------------------------------------------------------------
# operator helpers (matrix-free, all 2-D)
# ---------------------------------------------------------------------------

def _blur(img: np.ndarray, sigma: float) -> np.ndarray:
    """Isotropic Gaussian blur with periodic boundary (self-adjoint)."""
    return gaussian_filter(img, sigma=sigma, mode="wrap")


def _downsample(img: np.ndarray, scale: int) -> np.ndarray:
    return img[::scale, ::scale]


def _upsample_adjoint(lr: np.ndarray, hr_shape: tuple, scale: int) -> np.ndarray:
    """Adjoint of downsampling: insert LR values on a zero HR grid."""
    out = np.zeros(hr_shape, dtype=lr.dtype)
    out[::scale, ::scale] = lr
    return out


_LAP_KERNEL = np.array([[0, -1, 0],
                         [-1, 4, -1],
                         [0, -1, 0]], dtype=np.float64)   # = D^T D


def _laplacian(img: np.ndarray) -> np.ndarray:
    """Apply (D_h^T D_h + D_v^T D_v) with periodic boundary."""
    return convolve2d(img, _LAP_KERNEL, mode="same", boundary="wrap")


# ---------------------------------------------------------------------------
# SRProblem
# ---------------------------------------------------------------------------

class SRProblem:
    """
    Parameters
    ----------
    hr_shape : (H, W)  –  target HR resolution
    y        : np.ndarray  –  LR observation (H/scale × W/scale)
    scale    : downsampling factor (default 2)
    sigma    : Gaussian blur std-dev (default 1.0)
    lam      : regularisation weight lambda (default 1e-3)
    """

    def __init__(self, hr_shape: tuple, y: np.ndarray,
                 scale: int = 2, sigma: float = 1.0, lam: float = 1e-3):
        self.hr_shape = hr_shape
        self.b = y.ravel().astype(np.float64)
        self.scale = scale
        self.sigma = sigma
        self.lam = lam
        self.n = hr_shape[0] * hr_shape[1]        # number of unknowns
        self._eval_count = 0

    # -- forward operator A and its adjoint A^T --

    def _A(self, x: np.ndarray) -> np.ndarray:
        img = x.reshape(self.hr_shape)
        return _downsample(_blur(img, self.sigma), self.scale).ravel()

    def _AT(self, r: np.ndarray) -> np.ndarray:
        lr_shape = (self.hr_shape[0] // self.scale,
                    self.hr_shape[1] // self.scale)
        img = r.reshape(lr_shape)
        return _blur(_upsample_adjoint(img, self.hr_shape, self.scale),
                     self.sigma).ravel()

    # -- objective and gradient --

    def objective(self, x: np.ndarray) -> float:
        self._eval_count += 1
        r = self._A(x) - self.b
        lx = _laplacian(x.reshape(self.hr_shape)).ravel()
        return 0.5 * float(r @ r) + 0.5 * self.lam * float(x @ lx)

    def gradient(self, x: np.ndarray) -> np.ndarray:
        r = self._A(x) - self.b
        lx = _laplacian(x.reshape(self.hr_shape)).ravel()
        return self._AT(r) + self.lam * lx

    def matvec(self, x: np.ndarray) -> np.ndarray:
        """Hessian-vector product  H x  (used by linear CG)."""
        return self._AT(self._A(x)) + self.lam * _laplacian(
            x.reshape(self.hr_shape)).ravel()

    # -- convenience --

    def rhs(self) -> np.ndarray:
        """Right-hand side of the normal equations:  A^T b."""
        return self._AT(self.b)

    @staticmethod
    def make_lr(hr: np.ndarray, scale: int = 2,
                sigma: float = 1.0, noise_std: float = 0.5) -> np.ndarray:
        """Simulate LR observation from a clean HR image."""
        rng = np.random.default_rng(0)
        lr = _downsample(_blur(hr.astype(np.float64), sigma), scale)
        return lr + rng.normal(0, noise_std, lr.shape)
