import numpy as np
import scipy as sc
from scipy.fft import fft
from scipy.integrate import quad
from scipy.interpolate import interp1d
import matplotlib.pyplot as plt
from scipy.special import polygamma

from scipy.special import psi



# Constants
h = 1.0
ħ = h / (2 * np.pi)
e = 1.0
period=1
Ω = 2 * np.pi/period
omega=Ω
𝒯 = 1.0*2*np.pi/omega

def heaviside(x):
    return np.where(x < 0, 0.0, np.where(x > 0, 1.0, 0.95))

def fermi(ω, T):
    if T == 0:
        return heaviside(-ω)
    return 1.0 / (np.exp(ω / T) + 1)

def δ(x, y):
    return 1.0 if x == y else 0.0

def trapz_integrate(x, y):
    return sc.integrate.trapezoid(y, x)




def Phi(delta, Gamma, theta):
    """Phi_theta(d) = Im psi(1/2 + (Gamma + i d)/(2 pi theta)), a thermally smeared arctan.

    theta = 0 returns the exact zero-temperature limit arctan(d/Gamma).
    """
    delta = np.asarray(delta, dtype=float)
    if theta <= 0:
        return np.arctan(delta / Gamma)
    return np.imag(psi(0.5 + (Gamma + 1j * delta) / (2 * np.pi * theta)))


def Q_finite(q, Gamma, theta, eps0=0.0, N=7000, Gamma_L=None, Gamma_R=None, chunk=2000):
    """dc current vs q (scalar or array); Gamma_L, Gamma_R default to Gamma.

    N truncates the sideband sum to |n| <= N. The truncation error falls off as 1/N^2 on
    resonance, but only as 1/N once eps0 != 0 (the +-pi/2 sideband tails then no longer
    cancel pairwise), so raise N for accurate detuned work.
    """
    q_arr = np.atleast_1d(np.asarray(q, dtype=float))
    GL = Gamma if Gamma_L is None else Gamma_L
    GR = Gamma if Gamma_R is None else Gamma_R

    Phi0 = Phi(eps0, Gamma, theta)
    out = np.zeros_like(q_arr)
    for a in range(-N, N + 1, chunk):                      # chunked to bound memory
        n = np.arange(a, min(a + chunk, N + 1))[None, :]
        u = q_arr[:, None] + n                             # u = n + q
        out += np.sum(np.sinc(u) ** 2 * (Phi0 - Phi(eps0 - u, Gamma, theta)), axis=1)
    out *= GL * GR / Gamma
    return out if np.ndim(q) else out[0]



def Q_zero(q, Gamma, eps0=0.0):
    """Gamma >~ hbar*Omega closed form; error O(exp(-2 pi Gamma)), no condition on eps0."""
    return Gamma * (Gamma * np.sin(2 * np.pi * q) + eps0 * (1 - np.cos(2 * np.pi * q))) \
        / (2 * np.pi * (eps0 ** 2 + Gamma ** 2))


