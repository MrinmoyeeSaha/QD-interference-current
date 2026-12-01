"""Plot the three adjacent CSV files. Run: python plot_figures.py

The only explicitly installed Python package is Matplotlib. Exact manuscript
typography uses LaTeX; see README.md. No project modules or binary data files
are needed. Default output: overwrite the three adjacent PDFs.
"""

import argparse
import csv
import math
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import AutoMinorLocator, MultipleLocator, FormatStrFormatter
from matplotlib.transforms import Bbox


HERE = Path(__file__).resolve().parent
INF = float('inf')
COLORS = {0: '#b34e4a', 1: '#d78018', 2: '#899724', 4: '#218565',
          8: '#195e88', INF: '#8249a2'}
WIDTH_COLORS = {.01: '#195e88', .05: '#218565'}
U_STYLES = {0: '-', 2: '-.', INF: '--'}
COLUMN_PT, GUTTER_PT = 246., 18.
COLUMN_IN = COLUMN_PT / 72.27
TEXT_IN = (2 * COLUMN_PT + GUTTER_PT) / 72.27
BOTTOM, TOP, FRAME_HEIGHT = .363, .05, 2.035
HEIGHT = BOTTOM + FRAME_HEIGHT + TOP
STYLE = {
    'text.usetex': True,
    'font.family': 'serif', 'font.serif': ['Computer Modern Roman'],
    'font.size': 9, 'axes.labelsize': 9, 'axes.titlesize': 9,
    'axes.linewidth': .65,
    'xtick.labelsize': 9, 'ytick.labelsize': 9,
    'xtick.direction': 'in', 'ytick.direction': 'in',
    'xtick.top': True, 'ytick.right': True,
    'xtick.major.size': 3, 'ytick.major.size': 3,
    'xtick.minor.size': 1.6, 'ytick.minor.size': 1.6,
    'xtick.major.width': .6, 'ytick.major.width': .6,
    'legend.fontsize': 9, 'legend.frameon': False,
    'lines.linewidth': 1.25, 'pdf.fonttype': 42, 'ps.fonttype': 42,
    'savefig.bbox': None,
}


def read_curves(filename):
    """Group rows by (panel, U, pulse width), retaining original point order."""
    curves = {}
    with (HERE / filename).open(newline='') as file:
        reader = csv.DictReader(file)
        expected = ['panel', 'U_over_hbarGamma', 'eps0_over_hbarGamma', 'tauGamma', 'x', 'y']
        if reader.fieldnames != expected:
            raise ValueError(f'Unexpected CSV header: {filename}')
        for row in reader:
            u, width = float(row['U_over_hbarGamma']), float(row['tauGamma'])
            x, y = float(row['x']), float(row['y'])
            if not all(math.isfinite(value) for value in (x, y, width, float(row['eps0_over_hbarGamma']))):
                raise ValueError(f'Nonfinite data point: {filename}')
            if not math.isfinite(u) and u != INF:
                raise ValueError(f'Invalid interaction: {filename}')
            xs, ys = curves.setdefault((row['panel'], u, width), ([], []))
            xs.append(x)
            ys.append(y)
    for xs, _ in curves.values():
        if any(right <= left for left, right in zip(xs, xs[1:])):
            raise ValueError(f'Curve x values must increase strictly: {filename}')
    return curves


def polish(ax):
    ax.axhline(0, color='.72', lw=.5, zorder=0)
    ax.xaxis.set_minor_locator(AutoMinorLocator(2))
    ax.yaxis.set_minor_locator(AutoMinorLocator(2))
    ax.tick_params(which='both', pad=3)


def align_panel_letters(fig):
    renderer = fig.canvas.get_renderer()
    for ax in fig.axes:
        box = ax.yaxis.label.get_window_extent(renderer)
        x = ax.transAxes.inverted().transform(((box.x0 + box.x1) / 2, ax.bbox.y1))[0]
        for text in ax.texts:
            if text.get_text() in ('(a)', '(b)'):
                text.set_position((x, 1))


def paired(filename, selected, fixed):
    curves = read_curves(filename)
    expected = {(panel, u, 0.) for panel in ('a', 'b') for u in selected}
    if set(curves) != expected:
        raise ValueError(f'Unexpected panel/interaction selection: {filename}')
    fig = plt.figure(figsize=(TEXT_IN, HEIGHT))
    grid = fig.add_gridspec(1, 3, width_ratios=[COLUMN_PT, GUTTER_PT, COLUMN_PT],
                           left=0, right=1, bottom=0, top=1, wspace=0)
    panels = [fig.add_subfigure(grid[0, i]) for i in (0, 2)]
    bottom, top = BOTTOM / HEIGHT, 1 - TOP / HEIGHT
    axes = [panel.add_axes([.19, bottom, .78, top - bottom]) for panel in panels]
    current_ax, charge_ax = axes
    for panel, ax in zip(('a', 'b'), axes):
        for u in selected:
            label = r'$U/\hbar\Gamma=\infty$' if math.isinf(u) else fr'$U/\hbar\Gamma={u:g}$'
            xs, ys = curves[panel, u, 0.]
            ax.plot(xs, ys, color=COLORS[u], ls='-', label=label)
        polish(ax)
    current_ax.legend(loc='lower right', handlelength=2.2, borderaxespad=.5)
    charge_ax.set(xlabel=r'$\bar n$', ylabel=r'$N$', xlim=(0, 1.2))
    charge_ax.xaxis.set_major_locator(MultipleLocator(.25))
    current_ax.set(xlabel=r'$t\Gamma$', ylabel=r'$I(t)/e\Gamma$', xlim=(-.05, 1.9))
    current_ax.xaxis.set_major_locator(MultipleLocator(.5))
    if fixed:
        current_ax.set_yticks([0, -.05, -.10], labels=['$0.00$', '$-0.05$', '$-0.10$'])
    current_ax.axvline(0, color='.78', ls=':', lw=.5, zorder=0)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for ax, letter in zip(axes, ('a', 'b')):
        box = ax.yaxis.label.get_window_extent(renderer)
        x = ax.transAxes.inverted().transform(((box.x0 + box.x1) / 2, ax.bbox.y1))[0]
        ax.text(x, 1, f'({letter})', transform=ax.transAxes,
                ha='center', va='top', fontsize=9, clip_on=False)
    return fig


def finite_pulse():
    curves = read_curves('03_finite_pulse.csv')
    if set(curves) != {('a', u, width) for u in U_STYLES for width in WIDTH_COLORS}:
        raise ValueError('Unexpected Figure 3 interaction/width selection')
    fig, ax = plt.subplots(figsize=(COLUMN_IN, HEIGHT))
    fig.subplots_adjust(left=.19, right=.97, bottom=BOTTOM / HEIGHT, top=1 - TOP / HEIGHT)
    for width, color in WIDTH_COLORS.items():
        for u, style in U_STYLES.items():
            xs, ys = curves['a', u, width]
            ax.plot(xs, ys, color=color, ls=style)
    polish(ax)
    ax.axvline(0, color='.78', ls=':', lw=.5, zorder=0)
    ax.set(xlabel=r'$t\Gamma$', ylabel=r'$I(t)/e\Gamma$', xlim=(-.05, 1.9),
           ylim=(-.09137104961909286, .12255358439438188))
    ax.yaxis.set_major_locator(MultipleLocator(.05))
    ax.yaxis.set_major_formatter(FormatStrFormatter('%.2f'))
    ax.xaxis.set_major_locator(MultipleLocator(.5))
    handles = [Line2D([], [], color='.2', ls='-', label=r'$U=0$'),
               Line2D([], [], color='.2', ls='-.', label=r'$U/\hbar\Gamma=2$'),
               Line2D([], [], color='.2', ls='--', label=r'$U=\infty$')]
    interactions = ax.legend(handles=handles, loc='upper right', fontsize=9,
                             handlelength=2.8, labelspacing=.35, borderaxespad=.6)
    ax.add_artist(interactions)
    widths = [Line2D([], [], color=color, ls='-', label=fr'$\tau\Gamma={width:g}$')
              for width, color in WIDTH_COLORS.items()]
    ax.legend(handles=widths, loc='lower right', fontsize=9,
              handlelength=2.8, labelspacing=.35, borderaxespad=.6)
    return fig


def save_matched_pdfs(figures, paths):
    """Match physical axes sizes and crop vertically while preserving PDF widths."""
    padding = 1 / 72
    for _ in range(4):
        left_overhangs, right_overhangs = [], []
        for fig in figures:
            fig.canvas.draw()
            align_panel_letters(fig)
            fig.canvas.draw()
            renderer = fig.canvas.get_renderer()
            for ax in fig.axes:
                content = ax.get_tightbbox(renderer)
                left_overhangs.append((ax.bbox.x0 - content.x0) / fig.dpi)
                right_overhangs.append((content.x1 - ax.bbox.x1) / fig.dpi)
        left, right = max(left_overhangs) + padding, max(right_overhangs) + padding
        for fig in figures:
            for ax in fig.axes:
                ax.set_position([left / COLUMN_IN, BOTTOM / HEIGHT,
                                 1 - (left + right) / COLUMN_IN, FRAME_HEIGHT / HEIGHT])
    contents = []
    for fig in figures:
        fig.canvas.draw()
        contents.append(fig.get_tightbbox(fig.canvas.get_renderer()))
    bottom = min(box.y0 for box in contents) - padding
    top = max(box.y1 for box in contents) + padding
    for fig, path in zip(figures, paths):
        bounds = Bbox.from_extents(0, bottom, fig.get_figwidth(), top)
        fig.savefig(path, bbox_inches=bounds, pad_inches=0)
    sizes = [ax.bbox.size / fig.dpi for fig in figures for ax in fig.axes]
    if not all(all(math.isclose(a, b, rel_tol=1e-5, abs_tol=1e-8)
                       for a, b in zip(size, sizes[0])) for size in sizes):
        raise RuntimeError('Panel frame dimensions do not match')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=HERE,
                        help='PDF output directory (default: beside this script)')
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    names = ['01_fixed_level', '02_compensated', '03_finite_pulse']
    with plt.rc_context(STYLE):
        figures = [paired(names[0] + '.csv', (0., 2., 8., INF), fixed=True),
                   paired(names[1] + '.csv', (0., 1., 4., 8.), fixed=False),
                   finite_pulse()]
        paths = [output / (name + '.pdf') for name in names]
        save_matched_pdfs(figures, paths)
        for fig in figures:
            plt.close(fig)
    for path in paths:
        print(path)


if __name__ == '__main__':
    main()
