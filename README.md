# Negative interference currents in dynamically driven quantum dots

Code for the figures of the paper *Negative interference currents in dynamically
driven quantum dots*.

The code calculates the charge current and the heat (energy) current through a
non-interacting resonant level (quantum dot) between two leads, when one lead
is driven by a voltage pulse that injects a charge `q` (in units of `e`). It
gives:

- the time-resolved charge current for Gaussian pulses of finite width, at zero
  and finite temperature,
- the closed-form current for an infinitely short (delta) pulse, as a function
  of temperature and of the dot level `ε₀`,
- the total transferred charge `Q(q)` per pulse,
- the time-resolved heat current and the DC heat current `J_dc(q)`.

All energies are in units of `ħΓ` and all times are in units of `1/Γ`, where
`Γ` is the total tunnel coupling of the dot.

## Contents

| File | What it does |
|------|--------------|
| `QD_current.py` | Time-resolved charge current: fast numerics for finite-width pulses and analytical results for delta pulses |
| `QD_transferred_charge.py` | Transferred charge per pulse, `Q(q)`, at zero and finite temperature |
| `QD_heat.py` | Time-resolved heat current for Gaussian and Lorentzian pulses, with a Floquet cross-check |
| `QD_dc_heat.py` | DC heat current `J_dc(q)` from a Matsubara sum |
| `QD_Fig-1.ipynb` | Current for a finite-width pulse at different temperatures → `qd_current_diff_temp_finite_width.pdf` |
| `QD_Fig-2.ipynb` | Current for different pulse widths → `qd_current_diff_width.pdf` |
| `QD_Fig-3.ipynb` | Delta-pulse current at different temperatures and dot levels → `qd_current_delta_diff_temp.pdf`, `qd_current_delta_diff_eps.pdf` |
| `QD_Fig-4.ipynb` | Transferred charge `Q(q)` at different temperatures → `qd_dc_current_diff_temp.pdf` |
| `QD_Fig-5.ipynb` | Heat current: Gaussian and Lorentzian pulses compared (plots shown in the notebook, no file saved) |
| `QD_Fig-6.ipynb` | DC heat current `J_dc(q)` at different temperatures → `qd_dc_heat_diff_temp.pdf` |

Each notebook imports one of the modules and saves its figure as a PDF in the
same folder.

## Installation

The code was tested with Python 3.12, NumPy 1.26, SciPy 1.13 and Matplotlib 3.9.

With conda:

```bash
conda env create -f environment.yml
conda activate qd-interference-current
```

Or with pip:

```bash
pip install -r requirements.txt
```

The figure notebooks use `text.usetex = True`, so a LaTeX installation
(for example TeX Live or MiKTeX) must be on your `PATH`. If you do not have
LaTeX, set `"text.usetex": False` in the first cell of the notebook.

## Usage

```bash
jupyter lab
```

Open a notebook and select *Run → Restart Kernel and Run All Cells*. The
notebook must be in the same folder as the `QD_*.py` modules.

You can also use the modules directly:

```python
import numpy as np
import QD_current as current

t = np.linspace(-5, 15, 2000)                          # time in units of 1/Gamma
I = current.I_analytical_eps_T(t, 0.75, 1.0, 0.0, 0.5)  # q=0.75, Gamma=1, eps0=0, k_B T=0.5
```

## Citation

If you use this code, please cite the paper. The full reference will be added
here when the paper is published.

## License

This code is available under the MIT License. See [LICENSE](LICENSE).
