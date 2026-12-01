# Draft figures

This folder contains exactly three PDFs, their three CSV data files,
`plot_figures.py`, and this README. Copy these eight files together to any
folder. No original project files or simulation code are needed.

## Produce the plots

Use Python 3.10 or newer. Install Matplotlib (the reference figures were
generated with version 3.10.9):

```bash
python -m pip install matplotlib==3.10.9
```

Matplotlib installs its own Python dependencies automatically. The plotting
script itself uses only Matplotlib and the Python standard library.

The original typography uses LaTeX and Computer Modern. For an exact match,
install LaTeX with `type1cm`, `type1ec`, and the `dvipng` executable. On
Debian/Ubuntu, these can be installed with:

```bash
sudo apt-get install texlive-latex-extra cm-super dvipng
```

On other systems, install the equivalent components through a TeX
distribution. These are system tools, not additional Python packages.

Run this command from the folder containing the eight files:

```bash
python plot_figures.py
```

It reads the three CSVs and overwrites the three matching PDFs in this folder.
It does not create any other files here. To save PDFs elsewhere:

```bash
python plot_figures.py --output /path/to/output
```

Data paths are resolved relative to the script, so the files can be moved
together and the command can also be invoked from another working directory.
No graphical display is needed.

## CSV format

Each figure has one CSV containing all of its plotted curves. The columns are:

```text
panel,U_over_hbarGamma,eps0_over_hbarGamma,tauGamma,x,y
```

- `panel`: `a` or `b` for Figures 1 and 2; `a` for Figure 3.
- `U_over_hbarGamma`: interaction strength; `inf` means infinite interaction.
- `eps0_over_hbarGamma`: dot level energy.
- `tauGamma`: Gaussian voltage FWHM times Gamma; zero denotes a delta pulse.
- `x`, `y`: the actual numerical points drawn by the plotter, without
  smoothing, rescaling, or fitting. Rows are grouped into curves by panel,
  interaction, and pulse width; row order is retained.

| File/panel | x | y | Interactions U/(hbar Gamma) |
| --- | --- | --- | --- |
| `01_fixed_level.csv`, a | t Gamma | I_R/(e Gamma) | 0, 2, 8, infinity |
| `01_fixed_level.csv`, b | nbar | N = Q_R/e | 0, 2, 8, infinity |
| `02_compensated.csv`, a | t Gamma | I_R/(e Gamma) | 0, 1, 4, 8 |
| `02_compensated.csv`, b | nbar | N = Q_R/e | 0, 1, 4, 8 |
| `03_finite_pulse.csv`, a | t Gamma | I_R/(e Gamma) | 0, 2, infinity |

All currents and charges sum both spin species. They are signed quantities
using the stored convention for current into the right electrode. No extra
factor of two should be applied. Some data extend beyond the visible axis
limits; the plotter retains those limits from the selected manuscript figures.

## Parameters of the figures

All figures use k_B T/(hbar Gamma)=2 and symmetric reservoirs at the same
initial chemical potential.

- Figure 1: epsilon0=0, delta pulses. Panel a uses nbar=0.75; panel b scans
  nbar. The HEOM bandwidth is W/(hbar Gamma)=800.
- Figure 2: epsilon0=-U/2, delta pulses, with the same pulse-area convention
  and bandwidth as Figure 1.
- Figure 3: epsilon0=0 and nbar=0.75, with tau Gamma=0.01 and 0.05. The U=0
  curves use wide-band scattering. The interacting curves use HEOM with
  W/(hbar Gamma)=800 and hierarchy depth 3: N_k=12 for U/(hbar Gamma)=2,
  N_k=24 for infinite U. Blue and green identify widths 0.01 and 0.05;
  solid, dash-dot and dashed identify U=0,2,infinity respectively.

For Figure 3, in dimensionless time s=t Gamma, define
sigma=(tau Gamma)/(2 sqrt(ln 2)). The pulse is centered at zero and has phase
phi(s)=pi nbar [1+erf(s/sigma)], so its total phase change is 2 pi nbar.

## Styling and editing

All styling is in `plot_figures.py`: 9-point Computer Modern LaTeX text,
1.25-point curves, 0.65-point frames, inward ticks on all sides, and frameless
legends. Colors, interaction selections, line styles, and axis limits are
defined directly in that file.

The single-column width is 246 TeX points; paired figures use two columns
with an 18-TeX-point gutter. The frame height is 2.035 inches. The exporter
measures label extents across all three figures, matches their axes-frame
sizes, and crops vertically with 1 PDF point of padding while preserving the
exact PDF widths. Keep that export procedure to retain the manuscript layout.

Regenerate all three PDFs together after editing a CSV or the script. The
saved CSVs reproduce the displayed numerical curves; the script does not run
new transport simulations.
