"""
synthetic.py -- seeded generator for the simulated dataset (Methods, "Simulated data").
X has shape (60 observations, 256 channels).  Reproduces Table 1 exactly.
"""
import numpy as np

N_OBS, N_CH = 60, 256
WAVENUMBER = np.linspace(400, 1800, N_CH)
NOISE_SD = 0.06
CONC_SEED = 7


def _gauss(mu, sd, amp):
    return amp * np.exp(-0.5 * ((WAVENUMBER - mu) / sd) ** 2)


def spectra(amp4):
    """Four spectral profiles; the fourth is the broad band under study."""
    return np.vstack([_gauss(800, 40, 1.0),
                      _gauss(1100, 60, 0.8),
                      _gauss(1500, 30, 0.6),
                      _gauss(1450, 120, amp4)])


def concentrations(seed=CONC_SEED):
    rng = np.random.default_rng(seed)
    return np.abs(rng.standard_normal((N_OBS, 4))) * np.array([2, 1.5, 1, 0.6]) + 0.3


def noiseless(amp4, seed=CONC_SEED):
    return concentrations(seed) @ spectra(amp4)


def realisation(amp4, rng, seed=CONC_SEED):
    X0 = noiseless(amp4, seed)
    return X0 + rng.standard_normal(X0.shape) * NOISE_SD


if __name__ == "__main__":
    X = realisation(0.5, np.random.default_rng(1))
    print("X", X.shape, " s =", np.round(np.linalg.svd(X, compute_uv=False)[:5], 3))
