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



# Finite-temperature heat (energy) current. It is built from the SAME Matsubara sum as
# I_matsubara, only the weight differs -- the charge current takes the real part, the heat
# current brings in the IMAGINARY part of the cotangent ladder:
#
#   S(q) = sum_{k>=0} [ sin^2(pi q) cot(pi(q - z_k)) - sin(2 pi q)/2 ] / z_k^2,
#          z_k = eps0 + i Gamma_k,   Gamma_k = Gamma + (2k+1) pi theta
#
#   I = 2 (GL GR/Gamma) theta Re[ S ]
#   J = 2 (GL GR/Gamma) theta Re[ (eps0 + i Gamma) S ]
#     = 2 (GL GR/Gamma) theta [ eps0 Re S - Gamma Im S ]
#
# so on resonance the heat current is purely the imaginary part,
#   J|_{eps0=0} = -2 GL GR theta Im[S],
# which is term-by-term positive and reduces to the closed form in J_resonant below.
# Note the two Gammas play different roles: the outer GL GR/Gamma is the transmission
# strength, the i Gamma in the weight is the pole position (the half width). They coincide
# only for symmetric coupling. Units of h f^2, as IE is; energies in units of hbar*Omega = 1.



def _trigamma_complex(z):
    """psi'(z) for complex z; scipy's polygamma accepts real arguments only."""
    z = complex(z)
    acc = 0j
    while abs(z) < 15:
        acc += 1.0 / z ** 2
        z += 1.0
    iz = 1.0 / z
    return acc + iz * (1 + 0.5 * iz + iz ** 2 * (1/6 - iz ** 2 * (1/30 - iz ** 2 * (1/42 - iz ** 2/30))))


def _cot_ladder(phi, Gk):
    """cot(phi - i pi Gk) = [2t sin(2 phi) + i(1 - t^2)]/[1 + t^2 - 2t cos(2 phi)], t = exp(-2 pi Gk).

    Overflow-free, and makes the cot -> i tail behaviour explicit (t -> 0).
    """
    t = np.exp(-2 * np.pi * Gk)
    return (2 * t * np.sin(2 * phi) + 1j * (1 - t ** 2)) / (1 + t ** 2 - 2 * t * np.cos(2 * phi))


def _S_matsubara(q_arr, Gamma, theta, eps0, cut=25.0, kchunk=20000):
    """The complex Matsubara sum S(q); I and J are both real parts of weightings of it."""
    s2 = (np.sin(np.pi * q_arr) ** 2)[:, None]
    s2cot = (0.5 * np.sin(2 * np.pi * q_arr))[:, None]        # = sin^2(pi q) cot(pi q)
    phi = (np.pi * (q_arr - eps0))[:, None]

    K = int(np.ceil(max(0.0, (cut / np.pi - Gamma - np.pi * theta) / (2 * np.pi * theta))))
    S = np.zeros_like(q_arr, dtype=complex)
    for a in range(0, K, kchunk):
        Gk = Gamma + (2 * np.arange(a, min(a + kchunk, K)) + 1) * np.pi * theta
        zk = eps0 + 1j * Gk
        S += ((s2 * _cot_ladder(phi, Gk) - s2cot) / zk ** 2).sum(axis=1)
    w = 0.5 + (Gamma - 1j * eps0) / (2 * np.pi * theta)        # complex trigamma tail
    S += ((1j * s2 - s2cot) * (-_trigamma_complex(K + w) / (2 * np.pi * theta) ** 2)).ravel()
    return S


def J_finite(q, Gamma, theta, eps0=0.0, Gamma_L=None, Gamma_R=None, cut=25.0, kchunk=20000):
    """Heat current at finite theta and finite eps0; q scalar or array.

    Gamma is the half width (Gamma_L + Gamma_R)/2; Gamma_L, Gamma_R default to Gamma.
    theta = 0 defers to J_T0.
    """
    if theta <= 0:
        return J_T0(q, Gamma, eps0, Gamma_L, Gamma_R)
    q_arr = np.atleast_1d(np.asarray(q, dtype=float))
    GL = Gamma if Gamma_L is None else Gamma_L
    GR = Gamma if Gamma_R is None else Gamma_R
    S = _S_matsubara(q_arr, Gamma, theta, eps0, cut=cut, kchunk=kchunk)
    out = 2 * (GL * GR / Gamma) * theta * np.real((eps0 + 1j * Gamma) * S)
    return out if np.ndim(q) else out[0]


def J_resonant(q, Gamma, theta, Gamma_L=None, Gamma_R=None, cut=25.0):
    """eps0 = 0 closed form -- the heat-current analogue of I_finite, real trigamma tail only:

        J = 2 GL GR theta sin^2(pi q) sum_k sinh(2 pi Gk)/(Gk^2 [cosh(2 pi Gk) - cos(2 pi q)])
    """
    GL = Gamma if Gamma_L is None else Gamma_L
    GR = Gamma if Gamma_R is None else Gamma_R
    z = 0.5 + Gamma / (2 * np.pi * theta)
    K = int(np.ceil(max(0.0, (cut / np.pi - Gamma - np.pi * theta) / (2 * np.pi * theta))))
    tot = polygamma(1, K + z) / (2 * np.pi * theta) ** 2       # ratio -> 1 in the tail
    if K > 0:
        Gk = Gamma + (2 * np.arange(K) + 1) * np.pi * theta
        ex = np.exp(-2 * np.pi * Gk)                           # overflow-free sinh/(cosh - cos)
        tot += np.sum((1 - ex ** 2) / (1 + ex ** 2 - 2 * np.cos(2 * np.pi * q) * ex) / Gk ** 2)
    return 2 * GL * GR * theta * np.sin(np.pi * q) ** 2 * tot


# Zero-temperature heat current at ARBITRARY detuning -- the J analogue of I_T0, obtained
# from the same Matsubara sum by the same theta -> 0 limit. The ladder Gamma_k = Gamma +
# (2k+1) pi theta becomes dense with spacing 2 pi theta, so 2 theta sum_k -> (1/pi) int_Gamma^inf dx
# and, writing the complex summand as (X + iY)/z^2 with z = eps0 + i x,
#
#   X(x) = sin^2(pi q) sin(phi) cos(phi)/D(x) - sin(2 pi q)/2      (= Re of the cot term)
#   Y(x) = sin^2(pi q) sinh(pi x) cosh(pi x)/D(x)                  (= Im of the cot term)
#   phi  = pi (q - eps0),   D(x) = sinh^2(pi x) + sin^2(phi)
#
# Since 1/z^2 = (A - iB)/(eps0^2 + x^2)^2 with A = eps0^2 - x^2 and B = 2 eps0 x, the heat
# weight Re[(eps0 + i Gamma) (X + iY)/z^2] gives
#
#   J(T=0) = (GL GR/Gamma) (1/pi) int_Gamma^inf dx
#              [ eps0 (A X + B Y) - Gamma (A Y - B X) ] / (eps0^2 + x^2)^2
#
# The charge current is the same integral with the weight [ A X + B Y ], i.e. I_T0.
# eps0 = 0 collapses the bracket to Gamma x^2 Y and reproduces the theta -> 0 limit of
# J_resonant, because sinh(2 pi x)/[cosh(2 pi x) - cos(2 pi q)] = sinh cosh/(sinh^2 + sin^2(pi q)).
#
# For Gamma >~ hbar*Omega = 1 the whole integration range has D -> sinh^2(pi x), so
# X -> -sin(2 pi q)/2 and Y -> sin^2(pi q). Both elementary integrals then appear only as
#   int_Gamma^inf A dx/(...)^2 = -Gamma/(eps0^2 + Gamma^2),
#   int_Gamma^inf B dx/(...)^2 =  eps0/(eps0^2 + Gamma^2),
# the X combination cancels EXACTLY (eps0*A_int + Gamma*B_int = 0) and the Y combination is 1:
#
#   J ~= GL GR sin^2(pi q) / (pi Gamma),
#
# i.e. in the wide-band regime the heat current does not depend on the detuning at all, with
# error O(exp(-2 pi Gamma)). This is unlike the charge current, whose wide-band form keeps eps0.
# Units of h f^2 as for J_finite / J_resonant; energies in units of hbar*Omega = 1.


def _J_T0_scalar(q, Gamma, eps0, GL, GR):
    phi = np.pi * (q - eps0)
    s2 = np.sin(np.pi * q) ** 2
    s2cot = 0.5 * np.sin(2 * np.pi * q)         # = sin^2(pi q) cot(pi q), safe at integer q
    sc, ss = np.sin(phi) * np.cos(phi), np.sin(phi) ** 2

    def integrand(x):
        ex = np.exp(-np.pi * x)
        r = (2 * ex / (1 - ex ** 2)) ** 2        # 1/sinh^2(pi x), overflow-free
        den = 1.0 + ss * r                       # = D(x)/sinh^2(pi x)
        X = s2 * sc * r / den - s2cot
        Y = s2 / (np.tanh(np.pi * x) * den)
        A, B = eps0 ** 2 - x ** 2, 2 * eps0 * x
        return (eps0 * (A * X + B * Y) - Gamma * (A * Y - B * X)) / (eps0 ** 2 + x ** 2) ** 2

    val, _ = quad(integrand, Gamma, np.inf, limit=400)
    return GL * GR / Gamma / np.pi * val


def J_T0(q, Gamma, eps0=0.0, Gamma_L=None, Gamma_R=None):
    """Zero-temperature dc heat current at finite detuning; q scalar or array.

    Gamma is the half width (Gamma_L + Gamma_R)/2; Gamma_L, Gamma_R default to Gamma and
    only set the overall scale.
    """
    GL = Gamma if Gamma_L is None else Gamma_L
    GR = Gamma if Gamma_R is None else Gamma_R
    if np.ndim(q) == 0:
        return _J_T0_scalar(float(q), Gamma, eps0, GL, GR)
    return np.array([_J_T0_scalar(float(x), Gamma, eps0, GL, GR) for x in np.asarray(q)])


def J_zero(q, Gamma, eps0=0.0, Gamma_L=None, Gamma_R=None):
    """Gamma >~ hbar*Omega closed form; error O(exp(-2 pi Gamma)), no condition on eps0.

    The detuning drops out completely -- see the derivation above.
    """
    GL = Gamma if Gamma_L is None else Gamma_L
    GR = Gamma if Gamma_R is None else Gamma_R
    return GL * GR * np.sin(np.pi * q) ** 2 / (np.pi * Gamma)


# DC heat current for a FINITE-WIDTH pulse train, finite theta, arbitrary detuning. The pulse
# shape only enters through the sideband weights |p_n|^2; each sideband is a dc bias
# mu_n = q + n on the dot, and its energy integral is known in closed form:
#
#   J = GL GR sum_n |p_n|^2 int dE E/((E - eps0)^2 + Gamma^2) [f(E - mu_n) - f(E)]
#     = GL GR sum_n |p_n|^2 Re[ (1 + i eps0/Gamma) (Psi(mu_n) - Psi(0)) ],
#
#   Psi(mu) = psi(1/2 + (Gamma + i(eps0 - mu))/(2 pi theta))  ->  ln(Gamma + i(eps0 - mu))  at theta = 0.
#
# Re(Psi(mu_n) - Psi(0)) is the A term of J = eps0 I/e + A, and -Im(...)/Gamma is the charge
# integral, so this is the same split as in the Matsubara derivation above.
#
# The weights: for one pulse per period with Fourier weights A_k (A_0 = 1), the voltage is
# eV(tau)/hbar Omega = q + 2 q sum_{k>0} A_k cos(k tau), tau = Omega t, so the periodic phase is
#   phi(tau) = 2 q sum_{k>0} A_k sin(k tau)/k   and   p_n = int dtau/(2 pi) e^{-i phi} e^{i n tau}.
# The sum over k is the whole train, so overlapping Lorentzian tails are included exactly.
#   Gaussian:   A_k = exp(-(pi w k)^2/(4 ln 2))        Lorentzian:  A_k = exp(-pi w k)
# with w = FWHM/period for BOTH shapes. (leviton_coefficients uses the half width, w/2.)
# As w -> 0, A_k -> 1, |p_n|^2 -> sinc^2(q + n) and J_dc_pulse -> J_finite.
# In units of 1/Gamma the full width is Gamma FWHM/hbar = 2 pi Gamma w, with Gamma in hbar*Omega.


def _pulse_spectrum(shape, width, k):
    """Fourier weights A_k (k > 0) of one pulse; width = FWHM/period."""
    if shape == 'gaussian':
        return np.exp(-(np.pi * width * k) ** 2 / (4 * np.log(2)))
    if shape == 'lorentzian':
        return np.exp(-np.pi * width * k)
    raise ValueError(f"unknown pulse shape {shape!r}")


def _sideband_weights(q, shape, width):
    """(|p_n|^2, q + n) for the pulse train; only the weights that matter are kept."""
    M = 1 << int(np.ceil(np.log2(max(4096, 32 * (1 + abs(q)) / width))))
    k = np.arange(1, M // 2)
    C = np.zeros(M // 2 + 1, dtype=complex)
    C[1:-1] = -1j * M * q * _pulse_spectrum(shape, width, k) / k
    phi = np.fft.irfft(C, M)
    P = np.abs(np.fft.ifft(np.exp(-1j * phi))) ** 2     # ifft: c_n = int e^{-i phi} e^{+i n tau}
    keep = P > 1e-20
    return P[keep], q + np.fft.fftfreq(M, 1.0 / M)[keep]


def J_dc_pulse(q, Gamma, theta, eps0=0.0, shape='gaussian', width=0.1, Gamma_L=None, Gamma_R=None):
    """DC heat current of a Gaussian or Lorentzian pulse train; q scalar or array.

    width = FWHM/period (same meaning for both shapes); theta = 0 is allowed. Gamma is the
    half width (Gamma_L + Gamma_R)/2. Units of h f^2 as J_finite; energies in hbar*Omega = 1.
    """
    q_arr = np.atleast_1d(np.asarray(q, dtype=float))
    GL = Gamma if Gamma_L is None else Gamma_L
    GR = Gamma if Gamma_R is None else Gamma_R
    z0 = Gamma + 1j * eps0

    def Psi(z):
        return psi(0.5 + z / (2 * np.pi * theta)) if theta > 0 else np.log(z)

    out = np.empty(q_arr.size)
    for i, qi in enumerate(q_arr):
        P, mu = _sideband_weights(qi, shape, width)
        out[i] = np.sum(P * np.real((1 + 1j * eps0 / Gamma) * (Psi(z0 - 1j * mu) - Psi(z0))))
    out *= GL * GR
    return out if np.ndim(q) else out[0]


def plot_dc_heat_shapes(Gamma=1.0, width=0.1, theta_fixed=0.5, eps_fixed=2.0,
                        eps_list=(0.0, 1.0, 3.0), theta_list=(0.0, 0.5, 2.0), q_max=3.0):
    """J_dc vs q. Columns: Gaussian, Lorentzian. Top: several eps0. Bottom: several theta.

    Solid: width = FWHM/period. Dashed: Dirac delta limit, J_finite.
    """
    Q = np.linspace(0, q_max, 301)
    fig, ax = plt.subplots(2, 2, figsize=(7.05, 4.6), sharex=True, sharey='row')

    for col, shape in enumerate(('gaussian', 'lorentzian')):
        for j, e0 in enumerate(eps_list):
            ax[0, col].plot(Q, J_dc_pulse(Q, Gamma, theta_fixed, e0, shape, width), color=f'C{j}',
                            label=rf'$\epsilon_0={e0:g}$')
            ax[0, col].plot(Q, J_finite(Q, Gamma, theta_fixed, e0), '--', color=f'C{j}', lw=0.8)
        for j, th in enumerate(theta_list):
            ax[1, col].plot(Q, J_dc_pulse(Q, Gamma, th, eps_fixed, shape, width), color=f'C{j}',
                            label=rf'$k_BT={th:g}$')
            ax[1, col].plot(Q, J_finite(Q, Gamma, th, eps_fixed), '--', color=f'C{j}', lw=0.8)
        ax[0, col].set_title(rf'{shape.capitalize()}, FWHM $={width:g}\,\mathcal{{T}}$, $k_BT={theta_fixed:g}$')
        ax[1, col].set_title(rf'{shape.capitalize()}, FWHM $={width:g}\,\mathcal{{T}}$, $\epsilon_0={eps_fixed:g}$')
        ax[1, col].set_xlabel(r'$q$')

    for a in ax.flat:
        a.axhline(0, color='black', linewidth=0.7)
    for row in range(2):
        ax[row, 0].set_ylabel(r'$J_{\mathrm{dc}}\,/\,hf^{2}$')
        ax[row, 0].legend()
    fig.tight_layout()
    return fig, ax


if __name__ == "__main__":
    # Energies in units of hbar*Omega. Edit these, or call plot_dc_heat_shapes from a notebook.
    plot_dc_heat_shapes(Gamma=1.0, width=0.1, theta_fixed=0.5, eps_fixed=2.0,
                        eps_list=(0.0, 1.0, 3.0), theta_list=(0.0, 0.5, 2.0))
    plt.show()
