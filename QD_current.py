import numpy as np
import scipy as sc
from scipy.fft import fft
from scipy.integrate import quad
from scipy.interpolate import interp1d
import matplotlib.pyplot as plt


# Constants
h = 1.0
ħ =1 # h / (2 * np.pi)
hbar=h/(2*np.pi)
e = 1.0
𝒯 = 1
Ω = 2 * np.pi/𝒯
omega=Ω


def F(x, n, gamma):

    tau = gamma/(2*np.sqrt(np.log(2)))
    const = (tau*np.sqrt(np.pi)/2)*4*np.sqrt(np.pi*np.log(2))*n/gamma

    return const * sc.special.erf(x/tau)

def dF(x, n, gamma):
    tau0 = gamma/(2*np.sqrt(np.log(2)))
    const = (tau0*np.sqrt(np.pi)/2)*4*np.sqrt(np.pi*np.log(2))*n/gamma

    return const *  np.exp(-(x/tau0)**2) / tau0 #(2/np.sqrt(np.pi)) *



# -------------------------------------------------------------------------
# Fast replacement for I_time_resolved_zero / I_time_resolved_finite.
#
# Why the previous "optimized" cell was SLOWER: the cost of the originals is
# not the python loop, it is that F() (an erf) is evaluated on the full
# (s, tau) grid -> 2*grid_s*grid_tau = 1.1e8 erf calls per time point at the
# 7500x7500 default.  Vectorising the s-loop keeps every one of those calls
# and additionally makes the temporaries too big for cache, so it loses to the
# original, whose per-s arrays (7500 doubles = 60 kB) sit in L2.
#
# The fix is to remove the O(grid^2) erf calls.  Change of variables
#     a = s + tau/2 ,   b = s - tau/2        (unit Jacobian)
# maps the zero-T domain {0<=s<=N, |tau|<=2s, |tau|<=2(N-s)} *exactly* onto the
# square a,b in [0,N], and factorises the weight, exp(-2*Gamma*s) =
# exp(-Gamma*a) exp(-Gamma*b).  With
#     Re[(exp(-i phi/hbar)-1)/(i 2 pi tau)] = -sin(phi/hbar)/(2 pi tau)
# the current is
#
#   I(t) = Gamma^2/(2 pi) int_0^N da int_0^N db  e^{-Gamma a} e^{-Gamma b}
#              * chi(a-b) * [ -sin( (F(t-a) - F(t-b))/hbar ) ] / (a - b)
#
# so F is only needed on the 1-D grid t-a: O(grid) erf calls, not O(grid^2).
#
# Then expand sin(A_a - A_b) = sin A_a cos A_b - cos A_a sin A_b.  The
# trapezoidal double sum sum_ij c_i c_j M_ij collapses (T is antisymmetric) to
#
#       -2 * u . (T v)  +  sum_i c_i^2 M_ii ,
#       u = c * e^{-Gamma a} sin A ,  v = c * e^{-Gamma a} cos A ,  A = F(t-a)/hbar
#       T_ij = chi(a_i - a_j)/(a_i - a_j) ,  zero diagonal
#
# T is Toeplitz, so T v is a convolution -> FFT.  Cost per time point is
# O(grid log grid) instead of O(grid^2).
#
# The a=b diagonal is the tau->0 limit of the integrand, e^{-2 Gamma a} F'(t-a)/hbar.
# CAREFUL: dF() in the previous cell is *not* F' -- the 2/sqrt(pi) is commented
# out there -- so the true derivative is redefined below as Fp().  Using dF()
# here leaves an O(h) error that kills the second-order convergence.
#
# Checks performed:
#   * reproduces the originals to 1e-6..1e-15 relative at every parameter set
#     used in this notebook, and is second-order convergent (the originals are
#     converged only for gamma >~ 0.005 and T <~ 50);
#   * for gamma=0.002 the original needs grid ~14000 to reach what this gets at
#     grid 8000; at T=5000 the original is still ~40% off while this matches the
#     analytic chi -> (pi^2/2) tau_beta delta(tau) limit to 5 digits.
#
# Timings (this machine, 5 time points, zero-T, n=0.75, gamma=0.1, N=5):
#   original 22.5 s   ->   this 0.02 s .   The 300-point finite-T curves drop
#   from ~11 min each to 0.1-1.5 s (the T=5000 curve takes ~50 s because
#   resolving tau_beta = 6.4e-5 genuinely needs a fine grid; pass grid=100000
#   explicitly there if you want it faster).
# -------------------------------------------------------------------------
from scipy.fft import rfft, irfft, next_fast_len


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


def _auto_grid(Gamma, gamma, N, tau_beta=None, per_scale=8, cap=1 << 21, eps0=0.0):
    """Grid fine enough to resolve the pulse width, 1/Gamma, the thermal time and
    the eps0 oscillation hbar/|eps0|."""
    scales = [gamma / (2 * np.sqrt(np.log(2))), 1.0 / Gamma]
    if tau_beta is not None:
        scales.append(tau_beta)
    if eps0:
        scales.append(ħ / abs(eps0))
    return int(min(cap, max(2000, np.ceil(N / (min(scales) / per_scale)) + 1)))


# Level position eps0 (measured from the common lead chemical potential).  It
# multiplies the tau = a - b integrand by e^{-i eps0 tau/hbar}, so
#
#   Re[ e^{i e0 tau} (e^{-i phi/hbar} - 1) / (i 2 pi tau) ]
#         = [ sin(e0 tau - phi/hbar) - sin(e0 tau) ] / (2 pi tau) ,   e0 = -eps0/hbar
#
# which is the eps0 = 0 result -sin(phi/hbar)/(2 pi tau) when e0 = 0.  Both terms
# are again of the form sin(X_a - X_b), so each one collapses with the SAME odd
# Toeplitz kernel:  with X_i on the grid,
#
#   sum_ij c_i c_j w_i w_j T_ij sin(X_i - X_j) = 2 * (c w sin X) . (T (c w cos X))
#
# The first term uses X = e0 a - F(t-a)/hbar, the second X = e0 a.  The second one
# carries no t, so its scalar is built once before the time loop.
# The a = b diagonal is unchanged: as tau -> 0 the eps0 phase cancels between the
# two sines and the limit stays e^{-2 Gamma a} F'(t-a)/hbar.
# Sign convention: e0 = -eps0/hbar makes this match the cos(eps0 u/hbar - pi q) of
# I_analytical_eps / I_analytical_eps_T.  Verified: for n = 0.3, Gamma = 1, N = 12
# and gamma = 0.002 the numerics agree with those closed forms to 1-6%, i.e. to the
# same finite-width error that the eps0 = 0 case already has (1.9%), and the error
# falls off linearly in gamma.


def _I_core(Gamma, t_array, n, gamma, N, grid, tau_beta, eps0=0.0):
    a = np.linspace(0.0, N, grid)
    h = a[1] - a[0]
    c = np.ones(grid)
    c[0] = c[-1] = 0.5                                  # trapezoid weights
    w = np.exp(-Gamma * a)

    # FFT of the odd Toeplitz kernel k[m] = chi(m h/tau_beta)/(m h), k[0] = 0
    L = next_fast_len(2 * grid)
    kv = np.zeros(L)
    m = np.arange(1, grid)
    k = 1.0 / (h * m)
    if tau_beta is not None:
        k = k * _chi(h * m / tau_beta)
    kv[1:grid] = k
    kv[L - grid + 1:] = -k[::-1]
    Kf = rfft(kv)

    c2 = c * c
    cw = c * w
    pref = Gamma ** 2 / (2 * np.pi) * h * h
    t_array = np.atleast_1d(np.asarray(t_array, dtype=float))
    I_out = np.empty(t_array.size)
    vpad = np.zeros(L)

    def _sum_sin(X):
        """sum_ij c_i c_j w_i w_j T_ij sin(X_i - X_j) = 2 (c w sin X).(T (c w cos X))."""
        vpad[:grid] = cw * np.cos(X)
        Tv = irfft(Kf * rfft(vpad), L)[:grid]
        return 2.0 * ((cw * np.sin(X)) @ Tv)

    e0 = -eps0 / ħ
    # second sine, X = e0 a: no t dependence, so build it once
    S_eps = _sum_sin(e0 * a) if eps0 else 0.0

    for idx, t in enumerate(t_array):
        x = t - a
        theta = e0 * a - F(x, n, gamma) / ħ
        diag = (w * w) * (Fp(x, n, gamma) / ħ)          # tau -> 0 limit
        I_out[idx] = pref * (_sum_sin(theta) - S_eps + c2 @ diag)
    return I_out


def I_time_resolved_zero_fast(Gamma, t_array, n, gamma, N, grid=None, eps0=0.0):
    if grid is None:
        grid = _auto_grid(Gamma, gamma, N, eps0=eps0)
    return _I_core(Gamma, t_array, n, gamma, N, grid, None, eps0)


def I_time_resolved_finite_fast(Gamma, t_array, n, gamma, T, N, grid=None, eps0=0.0):
    tau_beta = ħ / (np.pi * T)
    if grid is None:
        grid = _auto_grid(Gamma, gamma, N, tau_beta, eps0=eps0)
    return _I_core(Gamma, t_array, n, gamma, N, grid, tau_beta, eps0)


# Use the fast versions in every cell below (comment out to keep the originals).
I_time_resolved_zero = I_time_resolved_zero_fast
I_time_resolved_finite = I_time_resolved_finite_fast



# Closed-form  I(t) with a finite level position eps_0 (Gamma_L = Gamma_R = Gamma) for delta pulse
#
#   I(t) = (2 e * Gamma_L * Gamma_R / pi) * sin(pi*q) * Theta(t)
#          * [ e^{-2 Gamma t}/Gamma          * \int_0^t   sinh(Gamma u)/u cos(eps_0 u - pi q) du
#            + (1 - e^{-2 Gamma t})/(2 Gamma) * \int_t^inf e^{-Gamma u}/u cos(eps_0 u - pi q) du ]
#
# The cos(eps_0 u - pi q) factor spoils the Shi/E_1 closed forms, so both
# integrals are done numerically with scipy.integrate.quad.
#   - inner integrand sinh(Gamma u)/u -> Gamma as u->0 (removable singularity, guarded below)
#   - outer integral has positive lower limit t>0 and decays as e^{-Gamma u}, so it converges

def _inner_integrand(u, eps0, q, Gamma):
    # sinh(Gamma u)/u * cos(eps0 u - pi q); limit Gamma*cos(pi q) as u->0
    s = Gamma if abs(u) < 1e-12 else np.sinh(Gamma*u)/u
    return s * np.cos(eps0*u - np.pi*q)

def _outer_integrand(u, eps0, q, Gamma):
    return np.exp(-Gamma*u)/u * np.cos(eps0*u - np.pi*q)

def I_analytical_eps(t_array, q, Gamma, eps0):
    """Current vs time including the level position eps0 (Gamma_L=Gamma_R=Gamma)."""
    t = np.asarray(t_array, dtype=float)
    I = np.zeros_like(t)
    prefactor = 2 * e * Gamma * Gamma / np.pi * np.sin(np.pi*q)   # Gamma_L=Gamma_R=Gamma

    for k, tk in enumerate(t):
        if tk <= 0:                          # Theta(t)
            continue
        int1, _ = quad(_inner_integrand, 0.0, tk, args=(eps0, q, Gamma), limit=200)
        int2, _ = quad(_outer_integrand, tk, np.inf, args=(eps0, q, Gamma), limit=200)
        bracket = (np.exp(-2*Gamma*tk)/Gamma) * int1 \
                  + ((1 - np.exp(-2*Gamma*tk))/(2*Gamma)) * int2
        I[k] = prefactor * bracket
    return I



# Finite-temperature closed form for the current, with C = 2 e Gamma_L Gamma_R theta sin(pi q):
#
#   I(t) = C/Gamma * e^{-2 Gamma t} * \int_0^t du cos(eps0 u/hbar - pi q) sinh(Gamma u)/sinh(u/tau_beta)
#        + C/(2 Gamma) * (1 - e^{-2 Gamma t}) * \int_t^inf du cos(eps0 u/hbar - pi q) e^{-Gamma u}/sinh(u/tau_beta)
#
# for t > 0 (I = 0 for t <= 0), with theta = k_B T the temperature in energy units and
# tau_beta = hbar/(pi theta) the thermal time.  Since theta/sinh(u/tau_beta) -> hbar/(pi u)
# as theta -> 0, T=0 reproduces the 1/u kernel of I_analytical_eps above.
#
# Both kernels are written in exponential form so that sinh() never overflows:
#   sinh(Gamma u)/sinh(b u) = e^{(Gamma-b)u} (1 - e^{-2 Gamma u})/(1 - e^{-2 b u}),   b = 1/tau_beta
#   e^{-Gamma u}/sinh(b u)  = 2 e^{-(Gamma+b) u}/(1 - e^{-2 b u})

def _kernel_inner(u, Gamma, T):
    """theta * sinh(Gamma u)/sinh(u/tau_beta); finite (-> theta*Gamma*tau_beta) as u -> 0."""
    if T <= 0.0:                                   # zero-temperature limit of theta/sinh
        return (Gamma if u < 1e-12 else np.sinh(Gamma*u)/u) * ħ/np.pi
    b = np.pi*T/ħ                                  # 1/tau_beta
    if b*u < 1e-8:                                 # sinh(Gamma u)/sinh(b u) -> Gamma/b
        return T * Gamma/b
    return T * np.exp((Gamma-b)*u) * (1.0 - np.exp(-2.0*Gamma*u))/(1.0 - np.exp(-2.0*b*u))


def _kernel_outer(u, Gamma, T):
    """theta * e^{-Gamma u}/sinh(u/tau_beta); ~ 1/u singular as u -> 0 (lower limit is t > 0)."""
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


def I_analytical_eps_T(t_array, q, Gamma, eps0, T, Gamma_L=None, Gamma_R=None,
                       u_max=None):
    """Current vs time at temperature theta = T (k_B = 1), level position eps0.

    Gamma is the total decay rate entering e^{-2 Gamma t}; Gamma_L, Gamma_R default to
    Gamma (symmetric coupling) and only set the overall scale C.  u_max truncates the
    second integral (default: 40 decay lengths of e^{-(Gamma + 1/tau_beta) u}).
    """
    t = np.asarray(t_array, dtype=float)
    I = np.zeros_like(t)

    GL = Gamma if Gamma_L is None else Gamma_L
    GR = Gamma if Gamma_R is None else Gamma_R
    C = 2 * e * GL * GR  * np.sin(np.pi*q)      # theta is carried inside the kernels

    if u_max is None:
        decay = Gamma + (np.pi*T/ħ if T > 0 else 0.0)
        u_max = 40.0/decay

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




