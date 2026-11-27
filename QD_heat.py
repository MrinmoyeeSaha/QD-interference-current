import numpy as np
import scipy as sc
from scipy.fft import fft
from scipy.integrate import quad
from scipy.interpolate import interp1d
import matplotlib.pyplot as plt
from scipy.special import polygamma

from scipy.special import psi
from scipy.special import shichi, exp1

from scipy.fft import fft, ifft
from scipy.fft import rfft, irfft, next_fast_len


# Constants
h = 1.0
ħ = 1.0   # same as QD_current_analytical.ipynb; F is normalised so that F(inf)-F(-inf) = 2*pi*n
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


# -------------------------------------------------------------------------
# Time-resolved HEAT current for the driven resonant level.
# General case: finite pulse width, finite temperature T, finite level position eps0.
#
# Same (a,b) = (s,s') double integral as the charge current, with t1 = t-a,
# t2 = t-b and D = t1-t2 = b-a:
#
#   I_h(t) = Gamma^2 Int_0^N Int_0^N da db e^{-Gamma(a+b)} Re{ e^{i eps0 (a-b)/hbar} *
#              [ hbar gamma(D/tau_beta)/(2 pi D^2) * (J*(t1)J(t2) - 1)
#              + (eV(t1)+eV(t2))/2 * chi(D/tau_beta)/(2 pi i D) * J*(t1)J(t2) ] }
#
# Here J*(t1)J(t2) = exp(-i[F(t2)-F(t1)]/hbar) and eV(t) = F'(t) = Fp(t).
# chi(x) = x/sinh(x) governs the charge current; gamma(x) = chi^2(x) cosh(x)
# governs the heat current.  Both equal 1 at x = 0, so T = 0 needs no special case.
#
# The a = b diagonal is the D -> 0 limit.  Each term alone diverges as 1/D, but the
# two divergences cancel and the limit is
#       e^{-2 Gamma a} [eV(t-a)]^2 / (4 pi hbar) ,
# which is exactly J_in = (e^2/2h) V^2, the heat current with no dot.  That is a
# useful check on the whole expression.
#
# Both kernels depend on a-b only, so both are Toeplitz and every sum is done by
# FFT, as for the charge current.  The drive factors separate as p_i conj(p_j),
# so the (eV(t1)+eV(t2)) term costs two extra convolutions.  The cost is
# O(grid log grid) per time point.
#
# Checks: agrees with a direct O(grid^2) evaluation to 1e-13; second-order
# convergent in the grid; and as gamma -> 0 it approaches the analytic
# short-pulse result of the notes, with an error of order gamma*ln(gamma).
# -------------------------------------------------------------------------


def F(x, n, gamma):

    tau = gamma/(2*np.sqrt(np.log(2)))
    const = (tau*np.sqrt(np.pi)/2)*4*np.sqrt(np.pi*np.log(2))*n/gamma

    return const * sc.special.erf(x/tau)


def Fp(x, n, gamma):
    """True dF/dx of F (dF() above is missing the 2/sqrt(pi) factor)."""
    tau0 = gamma / (2 * np.sqrt(np.log(2)))
    const = (tau0 * np.sqrt(np.pi) / 2) * 4 * np.sqrt(np.pi * np.log(2)) * n / gamma
    return const * (2 / np.sqrt(np.pi)) * np.exp(-(x / tau0) ** 2) / tau0


def _chi(r):
    """r/sinh(r), with the r->0 limit and no overflow for large r."""
    out = np.zeros_like(r)
    small = np.abs(r) < 1e-8
    ok = ~small & (np.abs(r) < 700.0)
    out[small] = 1.0
    out[ok] = r[ok] / np.sinh(r[ok])
    return out


def _gam(r):
    """gamma(x) = chi^2(x) cosh(x) = x^2 cosh(x)/sinh^2(x), with gamma(0) = 1."""
    out = np.zeros_like(r)
    small = np.abs(r) < 1e-8
    ok = ~small & (np.abs(r) < 350.0)
    out[small] = 1.0
    ro = r[ok]
    out[ok] = ro ** 2 * np.cosh(ro) / np.sinh(ro) ** 2
    return out


def _heat_grid(Gamma, pulse_scale, N, tau_beta, eps0, per_scale=8, cap=1 << 21):
    """Resolve the pulse, the level width, the thermal time and the eps0 oscillation.

    pulse_scale is the shortest time scale of the pulse (tau0 for the Gaussian, W for the Lorentzian).
    """
    scales = [pulse_scale, 1.0 / Gamma]
    if np.isfinite(tau_beta):
        scales.append(tau_beta)
    if eps0 != 0.0:
        scales.append(ħ / abs(eps0))
    return int(min(cap, max(2000, np.ceil(N / (min(scales) / per_scale)) + 1)))


def I_heat_time_resolved(Gamma, t_array, n, gamma, T, N, eps0=0.0, grid=None):
    """Heat current I_h(t) for a Gaussian pulse of charge n and width gamma (FWHM).

    T = 0 is allowed and gives the zero-temperature limit.
    """
    return I_heat_shape(Gamma, t_array,
                        lambda x: F(x, n, gamma), lambda x: Fp(x, n, gamma),
                        gamma / (2 * np.sqrt(np.log(2))), T, N, eps0, grid)


def I_heat_shape(Gamma, t_array, Fx, Fpx, pulse_scale, T, N, eps0=0.0, grid=None):
    """Heat current I_h(t) for ANY pulse shape.

    Fx(x)  : drive phase F(x) = int^x eV(t') dt'  (array in, array out)
    Fpx(x) : eV(x) = F'(x)
    pulse_scale : shortest time scale of the pulse, only used to choose the grid.
    For a pulse of charge n, F(inf) - F(-inf) = 2 pi hbar n.  Only differences of F
    enter, so the constant offset of F does not matter.
    """
    tau_beta = ħ / (np.pi * T) if T > 0 else np.inf
    if grid is None:
        grid = _heat_grid(Gamma, pulse_scale, N, tau_beta, eps0)

    a = np.linspace(0.0, N, grid)
    h_step = a[1] - a[0]
    c = np.ones(grid)
    c[0] = c[-1] = 0.5                                   # trapezoid weights

    # FFT of the two Toeplitz kernels, both with a zero diagonal
    L = next_fast_len(2 * grid)
    m = np.arange(1, grid)
    d = h_step * m
    r = d / tau_beta if np.isfinite(tau_beta) else np.zeros_like(d)
    k1 = _gam(r) / (2 * np.pi * d ** 2)                  # even
    k2 = -_chi(r) / (2 * np.pi * 1j * d)                 # odd
    K1 = np.zeros(L, complex)
    K2 = np.zeros(L, complex)
    K1[1:grid] = k1
    K1[L - grid + 1:] = k1[::-1]
    K2[1:grid] = k2
    K2[L - grid + 1:] = -k2[::-1]
    K1f, K2f = fft(K1), fft(K2)

    def conv(Kf, y):
        pad = np.zeros(L, complex)
        pad[:grid] = y
        return ifft(Kf * fft(pad))[:grid]

    w = np.exp(-Gamma * a)
    Eps = np.exp(1j * eps0 * a / ħ)
    c2 = c * c
    t_array = np.atleast_1d(np.asarray(t_array, dtype=float))
    I_out = np.empty(t_array.size)

    for idx, t in enumerate(t_array):
        x = t - a
        p = w * Eps * np.exp(1j * Fx(x) / ħ)             # carries the drive phase
        q = w * Eps                                      # the "-1" reference
        fp = Fpx(x)                                      # eV(t-a)
        s1 = (c * p) @ conv(K1f, c * p.conj())
        s2 = (c * q) @ conv(K1f, c * q.conj())
        s3 = (c * fp * p) @ conv(K2f, c * p.conj())
        s4 = (c * p) @ conv(K2f, c * fp * p.conj())
        diag = c2 @ (w * w * fp * fp / (4 * np.pi * ħ))  # -> J_in, the no-dot result
        I_out[idx] = Gamma ** 2 * h_step * h_step * np.real(
            ħ * (s1 - s2) + 0.5 * (s3 + s4) + diag)
    return I_out


# -------------------------------------------------------------------------
# Other pulse shapes.  Each one only supplies F(x) and eV(x) = F'(x) for I_heat_shape.
#
# Lorentzian (leviton) of charge n and half width W (HWHM):
#     eV(x) = 2 hbar n W/(x^2 + W^2),     F(x) = 2 hbar n arctan(x/W),
# so F(inf) - F(-inf) = 2 pi hbar n, the same normalisation as the Gaussian F above.
# The 1/x^2 tails of V are cut only by e^{-Gamma a}, so keep N >~ 8/Gamma.
#
# Any other shape: phase_from_voltage builds F by cumulative integration of a given
# eV(x) on a fine grid and interpolates it.  Outside [x_min, x_max] V is taken as zero.
# -------------------------------------------------------------------------

def F_lor(x, n, W):
    return 2 * ħ * n * np.arctan(x / W)


def Fp_lor(x, n, W):
    return 2 * ħ * n * W / (x ** 2 + W ** 2)


def I_heat_lorentzian(Gamma, t_array, n, W, T, N, eps0=0.0, grid=None):
    """Heat current I_h(t) for a Lorentzian pulse of charge n and half width W."""
    return I_heat_shape(Gamma, t_array,
                        lambda x: F_lor(x, n, W), lambda x: Fp_lor(x, n, W),
                        W, T, N, eps0, grid)


def phase_from_voltage(eV, x_min, x_max, num=200001):
    """Return (Fx, Fpx) for I_heat_shape from a callable eV(x).

    F is the cumulative trapezoid integral of eV on [x_min, x_max]; it is constant outside.
    num must resolve the shortest feature of eV.
    """
    xs = np.linspace(x_min, x_max, num)
    vs = eV(xs)
    Fs = np.concatenate(([0.0], np.cumsum(0.5 * (vs[1:] + vs[:-1]) * np.diff(xs))))

    def Fx(x):
        return np.interp(x, xs, Fs)

    def Fpx(x):
        x = np.asarray(x, dtype=float)
        return np.where((x >= x_min) & (x <= x_max), eV(x), 0.0)

    return Fx, Fpx


# -------------------------------------------------------------------------
# Dirac delta pulse (gamma -> 0): closed forms for the charge and heat current.
#
# Charge current (copied from QD_current_analytical.ipynb), C = 2 e Gamma_L Gamma_R sin(pi q):
#
#   I(t) = C/Gamma * e^{-2 Gamma t} * \int_0^t du cos(eps0 u/hbar - pi q) theta sinh(Gamma u)/sinh(u/tau_beta)
#        + C/(2 Gamma) * (1 - e^{-2 Gamma t}) * \int_t^inf du cos(eps0 u/hbar - pi q) theta e^{-Gamma u}/sinh(u/tau_beta)
#
# for t > 0 (I = 0 for t <= 0), with theta = k_B T and tau_beta = hbar/(pi theta).
# Since theta/sinh(u/tau_beta) -> hbar/(pi u) as theta -> 0, T = 0 gives the 1/u kernel.
#
# Both kernels are written in exponential form so that sinh() never overflows:
#   sinh(Gamma u)/sinh(b u) = e^{(Gamma-b)u} (1 - e^{-2 Gamma u})/(1 - e^{-2 b u}),   b = 1/tau_beta
#   e^{-Gamma u}/sinh(b u)  = 2 e^{-(Gamma+b) u}/(1 - e^{-2 b u})
# -------------------------------------------------------------------------

def _kernel_inner(u, Gamma, T):
    """theta * sinh(Gamma u)/sinh(u/tau_beta); finite (-> theta*Gamma*tau_beta) as u -> 0."""
    if T <= 0.0:                                   # zero-temperature limit of theta/sinh
        return (Gamma if u < 1e-12 else np.sinh(Gamma*u)/u) * ħ/np.pi
    b = np.pi*T/ħ                                  # 1/tau_beta
    if b*u < 1e-8:                                 # sinh(Gamma u)/sinh(b u) -> Gamma/b
        return T * Gamma/b
    return T * np.exp((Gamma-b)*u) * (1.0 - np.exp(-2.0*Gamma*u))/(1.0 - np.exp(-2.0*b*u))


def _kernel_outer(u, Gamma, T):
    """theta * e^{-Gamma u}/sinh(u/tau_beta) = hbar e^{-Gamma u} chi(u/tau_beta)/(pi u);
    ~ 1/u singular as u -> 0 (lower limit is t > 0)."""
    if T <= 0.0:
        return np.exp(-Gamma*u)/u * ħ/np.pi
    b = np.pi*T/ħ
    if b*u < 1e-8:
        return T * np.exp(-Gamma*u)/(b*u)
    return 2.0*T * np.exp(-(Gamma+b)*u)/(1.0 - np.exp(-2.0*b*u))


def _integrand_inner_T(u, eps0, q, Gamma, T):
    return _kernel_inner(u, Gamma, T) * np.cos(eps0*u/ħ - np.pi*q)


def _integrand_outer_T(u, eps0, q, Gamma, T):
    return _kernel_outer(u, Gamma, T) * np.cos(eps0*u/ħ - np.pi*q)


def _integrand_outer_sin_T(u, eps0, q, Gamma, T):
    return _kernel_outer(u, Gamma, T) * np.sin(eps0*u/ħ - np.pi*q)


def _u_max(Gamma, T):
    """Default cut-off: 40 decay lengths of e^{-(Gamma + 1/tau_beta) u}."""
    decay = Gamma + (np.pi*T/ħ if T > 0 else 0.0)
    return 40.0/decay


def I_analytical_eps_T(t_array, q, Gamma, eps0, T, Gamma_L=None, Gamma_R=None,
                       u_max=None):
    """Current vs time at temperature theta = T (k_B = 1), level position eps0.

    Gamma is the total decay rate entering e^{-2 Gamma t}; Gamma_L, Gamma_R default to
    Gamma (symmetric coupling) and only set the overall scale C.  u_max truncates the
    second integral (default: 40 decay lengths of e^{-(Gamma + 1/tau_beta) u}).
    """
    t = np.atleast_1d(np.asarray(t_array, dtype=float))
    I = np.zeros_like(t)

    GL = Gamma if Gamma_L is None else Gamma_L
    GR = Gamma if Gamma_R is None else Gamma_R
    C = 2 * e * GL * GR * np.sin(np.pi*q)       # theta is carried inside the kernels

    if u_max is None:
        u_max = _u_max(Gamma, T)

    for k, tk in enumerate(t):
        if tk <= 0:                            # Theta(t)
            continue
        int1, _ = quad(_integrand_inner_T, 0.0, tk,
                       args=(eps0, q, Gamma, T), limit=400)
        int2, _ = quad(_integrand_outer_T, tk, max(u_max, 2*tk),
                       args=(eps0, q, Gamma, T), limit=400)
        I[k] = C * ((np.exp(-2*Gamma*tk)/Gamma) * int1
                    + ((1 - np.exp(-2*Gamma*tk))/(2*Gamma)) * int2)
    return I


# -------------------------------------------------------------------------
# Heat current for the Dirac delta pulse:
#
#   J(t) = (eps0/e) I(t)
#          - (hbar Gamma_L Gamma_R/pi) sin(pi q) Theta(t)
#            * \int_t^inf du e^{-Gamma u}/u chi(u/tau_beta) sin(eps0 u/hbar - pi q)
#
# with chi(x) = x/sinh(x).  The integrand is hbar e^{-Gamma u} chi(u/tau_beta)/(pi u)
# = theta e^{-Gamma u}/sinh(u/tau_beta), i.e. the same _kernel_outer as in I(t), so
#
#   J(t) = (eps0/e) I(t) - Gamma_L Gamma_R sin(pi q) \int_t^inf du _kernel_outer(u) sin(eps0 u/hbar - pi q).
#
# As t -> 0+, J diverges as ln(t) (like I), which is integrable.  Nothing is lost at t = 0:
# the time integral of the finite-width I_heat_time_resolved converges to the integral of
# this J as the width goes to zero (Gamma sin^2(pi q)/pi at T = 0), with no V^2 divergence.
# -------------------------------------------------------------------------

def J_heat_delta(t_array, q, Gamma, eps0, T, Gamma_L=None, Gamma_R=None, u_max=None):
    """Heat current vs time for a Dirac delta pulse of charge q, level eps0, temperature T."""
    t = np.atleast_1d(np.asarray(t_array, dtype=float))
    J = np.zeros_like(t)

    GL = Gamma if Gamma_L is None else Gamma_L
    GR = Gamma if Gamma_R is None else Gamma_R

    if u_max is None:
        u_max = _u_max(Gamma, T)

    I = I_analytical_eps_T(t, q, Gamma, eps0, T, Gamma_L=GL, Gamma_R=GR, u_max=u_max)

    for k, tk in enumerate(t):
        if tk <= 0:                            # Theta(t)
            continue
        int_s, _ = quad(_integrand_outer_sin_T, tk, max(u_max, 2*tk),
                        args=(eps0, q, Gamma, T), limit=400)
        J[k] = (eps0/e) * I[k] - GL * GR * np.sin(np.pi*q) * int_s
    return J


# -------------------------------------------------------------------------
# Independent check: T = 0 Floquet scattering for a periodic pulse train.
#
# The drive factor exp(-i F(t)/hbar) = exp(-i q Omega t) sum_n p_n e^{-i n Omega t}, and the
# dot transmits with t(E) = i Gamma/(E - eps0 + i Gamma).  The excess charge and energy
# currents into the collector are
#
#   I(t) = (e/h) Re sum_l e^{i l Omega t} sum_n p_n* p_{n-l} int_0^{(n+q) hbar Omega} dE t*(E) t(E - l hbar Omega)
#   J(t) = (1/h) Re sum_l e^{i l Omega t} sum_n p_n* p_{n-l} int_0^{(n+q) hbar Omega} dE t*(E) t(E - l hbar Omega) (E - l hbar Omega/2)
#
# The lower limit 0 comes from sum_n p_n* p_{n-l} = delta_{l0}, which cancels the Fermi
# sea.  The E integrals are done in closed form (partial fractions, complex logs).
# For a period P >> 1/Gamma and >> the pulse width, one period reproduces the single
# pulse of I_heat_shape; this is a check of the time-domain code that shares no steps with it.
# -------------------------------------------------------------------------

def currents_floquet_T0(t_array, eV_per, Gamma, eps0, P=20.0, nmax=250, M=1 << 15):
    """(I(t), J(t)) at T = 0 for the periodic voltage eV_per(t) (period P, pulse at t = 0).

    The charge per period q is taken from the integral of eV_per over one period.
    t_array should lie in [-P/2, P/2].
    """
    w = 2 * np.pi / P
    ts = np.arange(M) * P / M - P / 2
    vs = eV_per(ts)
    Fs = np.concatenate(([0.0], np.cumsum(0.5 * (vs[1:] + vs[:-1]) * np.diff(ts))))
    Fs -= Fs[M // 2]                                            # F(0) = 0
    q = vs.sum() * (P / M) / (2 * np.pi * ħ)                    # charge per period
    g = np.exp(-1j * (Fs / ħ - q * w * ts))                     # periodic part of the drive factor

    c = np.fft.fft(g) / M                                       # g = sum_k c_k e^{i pi k} e^{i k w ts}
    k = np.fft.fftfreq(M, 1.0 / M).astype(int)
    ns = np.arange(-nmax, nmax + 1)
    pv = np.zeros(2 * nmax + 1, complex)
    keep = np.abs(k) <= nmax
    pv[-k[keep] + nmax] = c[keep] * np.exp(1j * np.pi * k[keep])   # p_n with n = -k

    a = 1j * Gamma
    t_array = np.atleast_1d(np.asarray(t_array, dtype=float))
    I = np.zeros(t_array.size)
    J = np.zeros(t_array.size)
    for l in range(-2 * nmax, 2 * nmax + 1):
        n = ns[(ns - l >= -nmax) & (ns - l <= nmax)]
        pp = pv[n + nmax].conj() * pv[n - l + nmax]
        b = l * w - 1j * Gamma
        u2 = (n + q) * w - eps0                                  # upper limit, measured from eps0
        La = np.log(u2 - a) - np.log(-eps0 - a)
        Lb = np.log(u2 - b) - np.log(-eps0 - b)
        cst = eps0 - l * w / 2                                   # E - l w/2 = u + cst
        cI = np.sum(pp * (La - Lb)) * Gamma ** 2 / (a - b)
        cJ = np.sum(pp * ((a + cst) * La - (b + cst) * Lb)) * Gamma ** 2 / (a - b)
        ph = np.exp(1j * l * w * t_array)
        I += e * np.real(ph * cI) / (2 * np.pi * ħ)
        J += np.real(ph * cJ) / (2 * np.pi * ħ)
    return I, J


def eV_lorentzian_train(x, n, W, P):
    """Periodic Lorentzian train sum_k 2 hbar n W/((x - kP)^2 + W^2), in closed form."""
    s = 2 * np.pi * W / P
    return 2 * ħ * n * (np.pi / P) * np.sinh(s) / (np.cosh(s) - np.cos(2 * np.pi * x / P))
