# Copyright IBM Corp. 2026
# SPDX-License-Identifier: Apache-2.0
"""Helpers for the univariate CoFrNet notebook: data, models, training, plots and widgets.

Everything is plain PyTorch/NumPy apart from `from cofrnet import CoFrNet`, so the notebook shows
how to use CoFrNets as ordinary modules.

The figures are `matplotlib.figure.Figure` objects made directly, not through pyplot: drawing
through pyplot inside widget callbacks gave blank or half-drawn figures in a live JupyterLab
kernel. In a script, use the functions that return a figure (`plot_results`, `plot_ladders`) and
`save_figure`; in a notebook, `show_figure` or `show`.
"""

import html
import io
import math
import sys
import textwrap
import time
from decimal import ROUND_HALF_UP, Decimal

import matplotlib
import numpy as np
import torch
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import to_hex
from matplotlib.figure import Figure
from matplotlib.text import Text

from cofrnet import CoFrNet, cont_frac, gershgorin_radii

try:
    from IPython import get_ipython
    from IPython.display import HTML, Image, clear_output, display
except ImportError:                      # plain Python without IPython: tables print as text
    get_ipython = None

# Univariate target functions of x in [-3, 3]. Each is a function of projections z_i = w_i * x;
# the weights are chosen so that the shape is visible on the domain and there are no poles in it.
FUNCTIONS = {
    'two_level': dict(label='2-level continued fraction: z1 + 1/(z2 + 1)', weights=(0.5, 0.25),
                      formula=lambda z: z[0] + 1 / (z[1] + 1)),
    'sinusoid': dict(label='Sinusoid: sin(z1)', weights=(2.0,),
                     formula=lambda z: np.sin(z[0])),
    'nested': dict(label='Nested rational: z1 / (z2 + 1/(z3 + 1))', weights=(1.0, 0.5, 0.25),
                   formula=lambda z: z[0] / (z[1] + 1 / (z[2] + 1))),
}

# The three CoFrNet variants: how the division by the continuant K[0] is protected, and for the
# last one how the partial denominators are reparameterized so that K[0] cannot reach 0.
VARIANTS = {
    'cap': dict(sign=1, division='cap', a_reparam=None),
    'logexp': dict(sign=1, division='logexp', a_reparam=None),
    'spd': dict(sign=-1, division=None, a_reparam='gershgorin_spd'),
}

DEFAULTS = dict(width=5, depth=5, steps=6000, lr=5e-3, n_train=1000, noise=0.1, seeds=3,
                clip=True)
DOMAIN = (-3.0, 3.0)       # the training range: the models never see data outside it
RUNAWAY_FACTOR = 10        # a value farther than this many robust std from the median is a runaway
RUNAWAY_SPANS = 10         # and, where the true function is known, than this many spans of it
VIEW_PAD = 0.05            # padding of a y view, as a fraction of its height (matplotlib's margin)
MARKERS = 'runaway_markers'  # gid of the markers at the edge of a view
Y_RANGES = ('everything', 'zoom to the true fit')


# --- Number formatting and tables ---------------------------------------------------------------

def format_number(value, tex=False):
    """A model number as text: the integer part is kept and the fractional part is rounded to 3
    significant digits, counted from its first non-zero digit, without trailing zeros.

    0.0012345 -> 0.00123, 12.1 -> 12.1, 13.012345 -> 13.0123, 12.0 -> 12, -0.054063 -> -0.0541,
    1234.5678 -> 1234.568. Magnitudes below 1e-4 or from 1e6 on would give absurdly long strings
    and use scientific notation with 3 significant digits instead (1.23e-05; with `tex`,
    1.23\\times 10^{-5}). Errors (MSE, NRMSE) are not formatted with this: they use `f'{v:.3f}'`."""
    value = float(value)
    if not math.isfinite(value):
        return str(value)
    if value == 0:
        return '0'
    if abs(value) < 1e-4 or abs(value) >= 1e6:
        mantissa, exponent = f'{value:.2e}'.split('e')
        mantissa = mantissa.rstrip('0').rstrip('.')
        if tex:
            return f'{mantissa}\\times 10^{{{int(exponent)}}}'
        return f'{mantissa}e{exponent}'
    exact = Decimal(repr(value))
    fraction = abs(exact) - int(abs(exact))
    if fraction == 0:
        return str(int(exact))
    decimals = 2 - fraction.adjusted()
    text = format(exact.quantize(Decimal(1).scaleb(-decimals), ROUND_HALF_UP), 'f')
    text = text.rstrip('0').rstrip('.') if '.' in text else text
    return '0' if text in ('-0', '') else text


def error_text(value):
    """An error measure (MSE, NRMSE, ...) with 3 decimal places; '-' if it is not finite."""
    return f'{value:.3f}' if np.isfinite(value) else '-'


def in_notebook():
    """Whether the code runs in a Jupyter kernel, where HTML can be displayed."""
    shell = get_ipython() if get_ipython else None
    return shell is not None and hasattr(shell, 'kernel')


def in_colab():
    """Whether the code runs in Google Colab."""
    return 'google.colab' in sys.modules


def html_table(headers, rows, caption=None, swatches=None):
    """A simple HTML table of strings that works in light and dark themes (no colours except the
    optional `swatches`, a dict from a first-column text to the colour of a small square)."""
    line = 'border-bottom:1px solid rgba(128,128,128,0.45);'
    cell = 'padding:3px 12px;font-variant-numeric:tabular-nums;'

    def td(i, text, tag='td'):
        align = 'left' if i == 0 else 'right'
        mark = ''
        if tag == 'td' and i == 0 and swatches and text in swatches:
            mark = f'<span style="color:{swatches[text]}">&#9632;</span> '
        weight = 'font-weight:600;' if tag == 'th' else ''
        return f'<{tag} style="{cell}{line}text-align:{align};{weight}">{mark}{html.escape(text)}</{tag}>'

    head = ''.join(td(i, h, 'th') for i, h in enumerate(headers))
    body = ''.join('<tr>' + ''.join(td(i, c) for i, c in enumerate(row)) + '</tr>' for row in rows)
    note = f'<caption style="caption-side:top;text-align:left;padding:2px 0 6px">{html.escape(caption)}</caption>' if caption else ''
    return f'<table style="border-collapse:collapse;margin:6px 0">{note}<tr>{head}</tr>{body}</table>'


def text_table(headers, rows, caption=None):
    """The same table as plain text."""
    widths = [max(len(str(r[i])) for r in [headers, *rows]) for i in range(len(headers))]
    lines = [caption] if caption else []
    for r in [headers, *rows]:
        lines.append('  '.join(str(c).ljust(wd) if i == 0 else str(c).rjust(wd)
                               for i, (c, wd) in enumerate(zip(r, widths))))
    return '\n'.join(lines)


def show_table(headers, rows, caption=None, swatches=None):
    """Displays a table as HTML in a notebook and prints it as text elsewhere."""
    if in_notebook():
        display(HTML(html_table(headers, rows, caption, swatches)))
    else:
        print(text_table(headers, rows, caption))


def show_text(*lines):
    """Displays lines of text, as HTML paragraphs in a notebook, printed elsewhere."""
    if in_notebook():
        display(HTML(''.join(f'<p style="margin:4px 0">{html.escape(line)}</p>' for line in lines)))
    else:
        print('\n'.join(lines))


# --- Data, models, training ---------------------------------------------------------------------

def make_data(function, n_train=1000, n_test=1000, noise=0.1, seed=0):
    """Samples a regression dataset from one of `FUNCTIONS`.

    x is uniform on `DOMAIN`, noise is Gaussian, and points whose noisy target lies outside the
    1st to 99th percentiles of the training targets are removed. Targets are standardized with
    the training mean and standard deviation. The data depend only on `seed`, so that different
    models and initializations see the same data. The plotting grid covers `DOMAIN` with spacing
    0.01.

    Returns:
        A dict of tensors X_train, y_train, X_test, y_test, f_test (the noise-free test targets)
        and X_grid, plus numpy arrays x_grid, f_grid (in the units of y) for plotting, with y_mean,
        y_std and the function's `label`.
    """
    spec = FUNCTIONS[function]
    weights = np.array(spec['weights'])[:, None]
    rng = np.random.default_rng(seed)

    def f(x):
        with np.errstate(divide='ignore', invalid='ignore'):
            return spec['formula'](weights * x[None, :, 0])

    def sample(n):
        x = rng.uniform(*DOMAIN, size=(n, 1))
        clean = f(x)
        return x, clean + noise * rng.standard_normal(n), clean

    X_train, y_train, _ = sample(n_train)
    X_test, y_test, f_test = sample(n_test)
    low, high = np.percentile(y_train, [1, 99])
    keep = (y_train >= low) & (y_train <= high)
    X_train, y_train = X_train[keep], y_train[keep]
    keep = (y_test >= low) & (y_test <= high)
    X_test, y_test, f_test = X_test[keep], y_test[keep], f_test[keep]
    x_grid = np.linspace(DOMAIN[0], DOMAIN[1], int(round((DOMAIN[1] - DOMAIN[0]) / 0.01)) + 1)[:, None]
    f_grid = f(x_grid)

    y_mean, y_std = y_train.mean(), y_train.std()
    t = lambda a: torch.as_tensor((a - y_mean) / y_std, dtype=torch.float32)[:, None]
    x = lambda a: torch.as_tensor(a, dtype=torch.float32)
    return dict(X_train=x(X_train), y_train=t(y_train), X_test=x(X_test), y_test=t(y_test),
                f_test=t(f_test), X_grid=x(x_grid), x_grid=x_grid[:, 0], f_grid=f_grid,
                y_mean=y_mean, y_std=y_std, label=spec['label'])


def make_model(name, *, width=5, depth=5, clip=True):
    """Builds a CoFrNet variant of `VARIANTS` (width ladders of the given depth)."""
    return CoFrNet(1, 1, width, depth, bias=True, clip=clip, compute_dtype='float32',
                   backward='autograd', **VARIANTS[name])


def count_params(model):
    """Number of trainable parameters of a model (buffers such as the clipping range are not)."""
    return sum(p.numel() for p in model.parameters())


def format_param_counts(*, width, depth, clip=True):
    """Parameter counts of every variant for the given sizes, as HTML, before any training."""
    by_count = {}
    for name in VARIANTS:
        count = count_params(make_model(name, width=width, depth=depth, clip=clip))
        by_count.setdefault(count, []).append(name)
    parts = [f"{', '.join(f'<code>{n}</code>' for n in names)} (width {width}, depth {depth}): "
             f"<b>{count}</b>" for count, names in by_count.items()]
    return '<b>Parameters</b> (before training): ' + ' &nbsp;|&nbsp; '.join(parts)


def nrmse(pred, target):
    """Root mean squared error divided by the standard deviation of `target`: 0 is a perfect fit
    and 1 is no better than predicting the mean."""
    return math.sqrt(float(((pred - target) ** 2).mean() / target.var(unbiased=False)))


def linear_fit_nrmse(data):
    """Clean test NRMSE of the least-squares linear fit, a reference: models stuck at it have
    learned nothing beyond a straight line."""
    X = torch.cat([data['X_train'], torch.ones(len(data['X_train']), 1)], 1)
    coef = torch.linalg.lstsq(X, data['y_train']).solution
    Xt = torch.cat([data['X_test'], torch.ones(len(data['X_test']), 1)], 1)
    return nrmse(Xt @ coef, data['f_test'])


def train(model, data, *, steps, lr):
    """Trains with full-batch Adam on the mean squared error.

    For a CoFrNet with clipping, the clipping range is recorded during training and applied in
    evaluation mode (see `cofrnet.MinMaxClipper`).

    Returns:
        A dict with the training `loss` per step (NaN after a divergence), the `seconds`, and
        `diverged`.
    """
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    losses = np.full(steps, np.nan)
    tic = time.perf_counter()
    diverged = False
    for step in range(steps):
        model.train()
        optimizer.zero_grad()
        loss = torch.nn.functional.mse_loss(model(data['X_train']), data['y_train'])
        if not math.isfinite(loss.item()):
            diverged = True
            break
        losses[step] = loss.item()
        loss.backward()
        optimizer.step()
    return dict(loss=losses, seconds=time.perf_counter() - tic, diverged=diverged)


def fit_clip_range(model, data):
    """Sets a CoFrNet's clipping range to that of its continued fractions on the training inputs
    with its final parameters, and puts the model in evaluation mode."""
    if getattr(model, 'clip', False):
        model.reset_clip()
        model.train()
        with torch.no_grad():
            model(data['X_train'])
    model.eval()


@torch.no_grad()
def evaluate(model, data):
    """Train, test and clean-test NRMSE, and the predictions on the plotting grid in the units of
    y, for a trained model. The clean test NRMSE compares with the noise-free function. For a
    CoFrNet with clipping, the range is first re-recorded with the final parameters."""
    fit_clip_range(model, data)
    grid = model(data['X_grid'])[:, 0].double().numpy() * data['y_std'] + data['y_mean']
    return dict(train=nrmse(model(data['X_train']), data['y_train']),
                test=nrmse(model(data['X_test']), data['y_test']),
                clean_test=nrmse(model(data['X_test']), data['f_test']),
                grid=grid)


def run(function, models, *, width, depth, steps, lr, seeds, clip=True, n_train=1000,
        noise=0.1, log=print):
    """Trains each of `models` (names in `VARIANTS`) for `seeds` initializations on one
    dataset (a key of `FUNCTIONS`), and returns a result dict for `show` and the views.

    The data are fixed (seed 0) and the seeds vary the initialization only, so the spread across
    seeds is due to initialization. `log` is called with a progress line after each run. Each
    run keeps its trained `model`, so that its parameters can be inspected.
    """
    data = make_data(function, n_train=n_train, noise=noise)
    nan_eval = dict(train=math.nan, test=math.nan, clean_test=math.nan,
                    grid=np.full(len(data['x_grid']), math.nan))
    results = {}
    for name in models:
        runs = []
        for seed in range(seeds):
            torch.manual_seed(seed)
            model = make_model(name, width=width, depth=depth, clip=clip)
            trained = train(model, data, steps=steps, lr=lr)
            scores = nan_eval if trained['diverged'] else evaluate(model, data)
            runs.append(dict(trained, **scores, params=count_params(model), model=model))
            note = ' (diverged)' if trained['diverged'] else f" clean test NRMSE {error_text(scores['clean_test'])}"
            log(f"  {name:7s} seed {seed}: {trained['seconds']:.1f}s{note}")
        results[name] = runs
    return dict(data=data, results=results, linear=linear_fit_nrmse(data), function=function)


# --- Figures ------------------------------------------------------------------------------------

COLORS = {'cap': '#0f62fe', 'logexp': '#6929c4', 'spd': '#009d9a'}
RED, GREY, LIGHT_GREY = '#da1e28', '#6f6f6f', '#c6c6c6'

FS_TITLE, FS_LABEL, FS_NOTE = 11, 10, 9   # points; at 100 dpi on screen, 9 pt is 12.5 px
FIG_WIDTH = 9.6                            # inches, so 960 px: a notebook output area does not shrink it
SCREEN_DPI = 100                           # figures are shown at this many pixels per inch ...
RENDER_DPI = 200                           # ... but rendered with this many, for sharper text


def new_figure(width, height):
    """A `Figure` with an Agg canvas, so that text can be measured when placing legends."""
    fig = Figure(figsize=(width, height))
    FigureCanvasAgg(fig)
    return fig


def polish(fig):
    """Common style: light grid, no top and right spines, and the text sizes (ticks and every
    other text at least `FS_NOTE`, axis labels at least `FS_LABEL`). Call it before laying the
    figure out."""
    for ax in fig.axes:
        for side in ('top', 'right'):
            ax.spines[side].set_visible(False)
        ax.grid(True, color='#8d8d8d', alpha=0.25, linewidth=0.6)
        ax.set_axisbelow(True)
        ax.tick_params(labelsize=FS_NOTE, length=3)
        for label in (ax.xaxis.label, ax.yaxis.label):
            label.set_fontsize(max(label.get_fontsize(), FS_LABEL))
    for text in fig.findobj(Text):
        if text.get_text().strip() and text.get_fontsize() < FS_NOTE:
            text.set_fontsize(FS_NOTE)


def below(fig, ax, gap=0.08):
    """Figure y coordinate `gap` inches under everything drawn for `ax` (ticks, label)."""
    box = ax.get_tightbbox(fig.canvas.get_renderer()).transformed(fig.transFigure.inverted())
    return box.y0 - gap / fig.get_figheight()


def legend_below(fig, ax, axes, ncol=3):
    """One legend for the figure with the entries of `axes` (once per label), directly under `ax`.
    Returns the figure y coordinate of its bottom."""
    handles = {}
    for a in axes:
        for handle, label in zip(*a.get_legend_handles_labels()):
            handles.setdefault(label, handle)
    position = ax.get_position()
    legend = fig.legend(list(handles.values()), list(handles), loc='upper center', ncol=ncol,
                        fontsize=FS_NOTE, frameon=False,
                        bbox_to_anchor=((position.x0 + position.x1) / 2, below(fig, ax)))
    box = legend.get_window_extent(fig.canvas.get_renderer()).transformed(fig.transFigure.inverted())
    return box.y0


def show_figure(fig):
    """Displays a figure in a notebook as a PNG that it renders itself, so that it does not depend
    on the backend of the notebook. It is rendered at `RENDER_DPI` and shown at the size it would
    have at `SCREEN_DPI`; the image is cropped to the figure's content."""
    buffer = io.BytesIO()
    fig.savefig(buffer, format='png', dpi=RENDER_DPI, bbox_inches='tight', pad_inches=0.1,
                facecolor='white')
    png = buffer.getvalue()
    pixels = int.from_bytes(png[16:20], 'big')
    display(Image(data=png, format='png', width=round(pixels * SCREEN_DPI / RENDER_DPI)))


def save_figure(fig, path):
    """Saves a figure to `path` the way `show_figure` renders it (`RENDER_DPI`, cropped)."""
    fig.savefig(path, dpi=RENDER_DPI, bbox_inches='tight', pad_inches=0.1, facecolor='white')


def plot_results(out, y_range='everything'):
    """Draws the fits against the true function and the training losses of a `run` result, and
    returns the figure. `y_range` is one of `Y_RANGES` (see `fit_view`)."""
    data, results = out['data'], out['results']
    fig = new_figure(FIG_WIDTH, 8.0)
    grid = fig.add_gridspec(3, 1, height_ratios=[4.4, 1.5, 2.2], hspace=0, left=0.085,
                            right=0.985, top=0.945, bottom=0.07)
    ax_fit, ax_loss = fig.add_subplot(grid[0]), fig.add_subplot(grid[2])

    ax_fit.scatter(data['X_train'][:, 0], to_y(data['y_train'][:, 0], data), s=3, c=LIGHT_GREY,
                   label='train data', zorder=1)
    ax_fit.plot(data['x_grid'], data['f_grid'], 'k--', lw=1.5, label='true function', zorder=3)
    for name, runs in results.items():
        for i, r in enumerate(runs):
            label = name if i == 0 else None
            ax_fit.plot(data['x_grid'], r['grid'], color=COLORS[name], lw=1.3, alpha=0.65,
                        label=label, zorder=2)
            ax_loss.plot(r['loss'], color=COLORS[name], lw=1.1, alpha=0.65)
    fit_view(ax_fit, y_range, span=truth_span(data))
    ax_fit.set_title(f"Fits against the true function: {data['label']}", loc='left',
                     fontsize=FS_TITLE, fontweight='bold')
    ax_fit.set(xlabel='x', ylabel='y')
    ax_loss.set_title('Training loss (MSE of the standardized y), one line per run', loc='left',
                      fontsize=FS_TITLE, fontweight='bold')
    ax_loss.set(xlabel='step', ylabel='MSE', yscale='log')
    polish(fig)
    legend_below(fig, ax_fit, [ax_fit], ncol=5)
    add_range_notes(fig, below(fig, ax_loss), y_range)
    return fig


def show(out, y_range='everything'):
    """Displays the figure of `plot_results` and the summary table of a `run` result (in a
    notebook; elsewhere only the table is printed, as text)."""
    if in_notebook():
        show_figure(plot_results(out, y_range))
    results = out['results']
    rows = []
    for name, runs in results.items():
        values = np.array([r['clean_test'] for r in runs])
        finite = values[np.isfinite(values)]
        at_linear = int((finite >= 0.95 * out['linear']).sum())
        stats = ([error_text(finite.min()), error_text(np.median(finite)), error_text(finite.max())]
                 if len(finite) else ['diverged', '-', '-'])
        rows.append([name, str(runs[0]['params']), *stats, f'{at_linear}/{len(runs)}',
                     f"{np.mean([r['seconds'] for r in runs]):.1f}"])
    show_table(['model', 'params', 'best', 'median', 'worst', 'at linear fit', 'seconds'], rows,
               caption=f"Clean test NRMSE over the seeds. Linear fit (reference): "
                       f"{error_text(out['linear'])}; a run is 'at linear fit' if it is less than "
                       f"5% better than that, i.e. it has learned little beyond a straight line.",
               swatches=COLORS)


# --- Parameters ---------------------------------------------------------------------------------

def parameter_rows(model):
    """Rows (name, shape, size, kind) of every parameter and buffer of a model, and a total row."""
    rows = [[name, str(tuple(p.shape)), str(p.numel()), 'parameter']
            for name, p in model.named_parameters()]
    rows += [[name, str(tuple(b.shape)), str(b.numel()), 'buffer (not trained)']
             for name, b in model.named_buffers()]
    return rows + [['total trainable', '', str(count_params(model)), '']]


def parameter_views(model):
    """Returns {label: 2-D array} of a model's parameters, shaped for reading.

    For a CoFrNet, the weights and biases of `linear_den` are reshaped to (width, depth): row w,
    column k is the partial denominator a_k of continued fraction w, in terms of the raw input x
    (a_k = weight * x + bias, before any `a_reparam`). Other parameters are shown as 2-D arrays,
    with vectors as a single row."""
    views = {}
    for name, p in model.named_parameters():
        values = p.detach().numpy()
        if name.startswith('linear_den') and hasattr(model, 'width'):
            values = values.reshape(model.width, model.depth)
        views[name] = values.reshape(1, -1) if values.ndim == 1 else values
    for name, b in model.named_buffers():
        views[f'{name} (buffer)'] = b.numpy().reshape(1, -1)
    return views


def best_seeds(results):
    """Returns {model name: seed} of the best run of each model, by (noisy) test NRMSE.

    The noisy test NRMSE is used, not the clean one, because in practice the noise-free function
    is not available. Diverged runs are skipped; if every run of a model diverged, seed 0."""
    best = {}
    for name, runs in results.items():
        scores = [(r['test'], seed) for seed, r in enumerate(runs) if not r['diverged']]
        best[name] = min(scores)[1] if scores else 0
    return best


def run_summary(out, name, seed):
    """One line with the NRMSEs of a run, and whether it is the best seed of its model."""
    r = out['results'][name][seed]
    if r['diverged']:
        return f"{name}, seed {seed}: diverged"
    star = ' (best seed, by test NRMSE)' if best_seeds(out['results'])[name] == seed else ''
    return (f"{name}, seed {seed}{star}: train NRMSE {error_text(r['train'])}, "
            f"test NRMSE {error_text(r['test'])}, clean test NRMSE {error_text(r['clean_test'])}")


def to_y(values, data):
    """Maps standardized values back to the units of y."""
    return np.asarray(values, dtype=np.float64) * data['y_std'] + data['y_mean']


# --- Y views and range notes --------------------------------------------------------------------

def runaway(values, min_distance=0.0):
    """Which of `values` (finite) are runaway: farther than `RUNAWAY_FACTOR` robust standard
    deviations from their median, where the robust standard deviation is 1.4826 times the median
    absolute deviation, and also farther than `min_distance`. None are if that deviation is 0.
    `min_distance` keeps real values that are large next to the others from being called runaway."""
    values = np.asarray(values, dtype=float)
    if not values.size:
        return np.zeros(0, dtype=bool)
    median = np.median(values)
    scale = 1.4826 * np.median(np.abs(values - median))
    if scale <= 0:
        return np.zeros(len(values), bool)
    distance = np.abs(values - median)
    return (distance > RUNAWAY_FACTOR * scale) & (distance > min_distance)


def truth_span(data):
    """Range (max - min) of the true function on the plotting grid."""
    truth = np.asarray(data['f_grid'], dtype=float)
    keep = np.isfinite(truth)
    return float(truth[keep].max() - truth[keep].min()) if keep.any() else 0.0


def fit_view(ax, y_range='everything', min_height=0.0, span=0.0):
    """Sets the y view of `ax` from the actual values drawn on it, and marks what is outside it.
    Call it after drawing.

    The limits are the minimum and maximum of the finite values of every line and scatter on `ax`
    (not guides such as axhline), with `VIEW_PAD` of padding. With `y_range` 'everything' the only
    values left out are the runaway ones (see `runaway`, judged among all the values on the axes
    and, if `span` is the span of the true function, also more than `RUNAWAY_SPANS` spans from
    their median; the true function and the training data are never runaway). With 'zoom to the
    true fit' the view comes from the true function alone. Every value outside the final view gets
    a triangle at the edge of the view, in the colour of its curve (collections with gid
    `MARKERS`), and `ax._range_note` says how many; `add_range_notes` puts the notes on the figure,
    not on the axes, so that they never cover data. `min_height` is the least height of the view,
    for curves that are nearly flat. Values that are not finite cannot be drawn and are counted in
    the note (the true function's own are not)."""
    lines = [line for line in ax.get_lines() if line.get_transform() == ax.transData]
    items = [(line.get_label(), np.asarray(line.get_xdata(), dtype=float),
              np.asarray(line.get_ydata(), dtype=float), to_hex(line.get_color())) for line in lines]
    items += [('scatter', np.asarray(c.get_offsets(), dtype=float)[:, 0],
               np.asarray(c.get_offsets(), dtype=float)[:, 1], '#8d8d8d') for c in ax.collections
              if len(c.get_offsets()) and c.get_gid() != MARKERS]
    if not items:
        return
    xs = np.concatenate([x for _, x, _, _ in items])
    ys = np.concatenate([y for _, _, y, _ in items])
    colors = np.concatenate([np.full(len(y), color, dtype=object) for _, _, y, color in items])
    is_truth = np.concatenate([np.full(len(y), label == 'true function') for label, _, y, _ in items])
    is_data = np.concatenate([np.full(len(y), label in ('true function', 'scatter'))
                              for label, _, y, _ in items])
    drawn = np.isfinite(xs) & np.isfinite(ys)
    gaps = int((~np.isfinite(ys) & ~is_truth).sum())

    pool = drawn.copy()
    if y_range == 'zoom to the true fit' and (pool & is_truth).any():
        pool = pool & is_truth
    flagged = np.zeros(len(ys), dtype=bool)
    if y_range == 'everything' and pool.any():
        flagged[pool] = runaway(ys[pool], min_distance=RUNAWAY_SPANS * span)
        flagged &= ~is_data
    kept = ys[pool & ~flagged]
    if not kept.size:
        return
    height = max(kept.max() - kept.min(), min_height, 1e-12)
    middle = (kept.max() + kept.min()) / 2
    pad = VIEW_PAD * height
    ax.set_ylim(middle - height / 2 - pad, middle + height / 2 + pad)

    low, high = ax.get_ylim()
    inset = 0.025 * (high - low)
    outside = 0
    for above, edge, marker in ((ys > high, high - inset, '^'), (ys < low, low + inset, 'v')):
        mask = drawn & above
        if mask.any():
            outside += int(mask.sum())
            ax.scatter(xs[mask], np.full(int(mask.sum()), edge), c=list(colors[mask]), marker=marker,
                       s=18, linewidths=0, zorder=7).set_gid(MARKERS)
    ax._range_note = dict(outside=outside, not_finite=gaps) if outside or gaps else None


def add_range_notes(fig, top, y_range='everything'):
    """Writes a few lines about the range notes of the axes of `fig` (see `fit_view`) below the
    figure y coordinate `top`, where they cannot hide data: how many values are marked at the edge
    of their axes, and why, and how many values are not finite. Nothing is written if there is
    nothing to say."""
    notes = [(ax, ax._range_note) for ax in fig.axes if getattr(ax, '_range_note', None)]
    outside = [(ax, n) for ax, n in notes if n['outside']]
    text = []
    if outside:
        reason = (f'runaway: more than {RUNAWAY_FACTOR} robust std and {RUNAWAY_SPANS} spans of the '
                  f'true function from the median' if y_range == 'everything'
                  else f'outside the y range "{y_range}"')
        text.append(f"{sum(n['outside'] for _, n in outside)} values outside the views are marked "
                    f"with triangles at the edge of their axes ({reason}).")
    not_finite = sum(n['not_finite'] for _, n in notes)
    if not_finite:
        text.append(f'{not_finite} values are not finite and not drawn.')
    if text:
        fig.text(0.01, top, textwrap.fill(' '.join(text), 118), fontsize=FS_NOTE, color='#a2191f',
                 va='top')


# --- Sums of chosen components ------------------------------------------------------------------
# A CoFrNet's output is a sum: the slope and the bias of the linear path, and one term per ladder.

SUM_MODES = ('chosen sum', 'add in order')
SLOPE, BIAS = 'slope', 'bias'


@torch.no_grad()
def cofrnet_parts(model, X):
    """Splits a CoFrNet's output on inputs X into its terms, using the module's own steps.

    The output is linear_direct(X) + sum over ladders w of linear_output.weight[0, w] * cf_w(X),
    where cf_w is the (clipped, in evaluation mode) continued fraction w. This repeats
    `CoFrNet.forward` without the final sum, so that each term can be looked at.

    Returns:
        A dict of standardized arrays: `direct` (n,), the (n, width) `ladders` (each already
        multiplied by its output weight), and `output`, the model's own output, to compare with.
    """
    model.eval()
    direct = model.linear_direct(X)[:, 0]
    a, b = model.partial_dens_nums(X)
    cf = cont_frac(a, b, sign=model.sign, division=model.division, backward=model.backward,
                   compute_dtype=model.compute_dtype)
    if model.clip:
        cf = model.clipper(cf)
    cf = cf.to(model.linear_output.weight.dtype)
    ladders = cf * model.linear_output.weight[0]
    return dict(direct=direct.numpy(), ladders=ladders.numpy(), output=model(X)[:, 0].numpy())


def cofrnet_components(model, data):
    """The terms of a CoFrNet's output on the plotting grid, in the units of y: a dict from the
    keys 'slope' (the slope part of linear_direct, w x), 'bias' (its bias, together with the offset
    y_mean that undoes the standardization) and the ladder numbers 0, 1, ... (o_w CF_w(x), clamped
    at evaluation) to arrays, and the model's own output. They add up to the output."""
    fit_clip_range(model, data)
    X = data['X_grid']
    parts = cofrnet_parts(model, X)
    scale = data['y_std']
    components = {SLOPE: float(model.linear_direct.weight.detach()[0, 0]) * X[:, 0].numpy() * scale,
                  BIAS: np.full(len(X), float(model.linear_direct.bias.detach()[0]) * scale + data['y_mean'])}
    for w in range(parts['ladders'].shape[1]):
        components[w] = parts['ladders'][:, w] * scale
    final = to_y(parts['output'], data)
    total = sum(components.values())
    assert np.abs(total - final).max() <= 1e-5 * max(1.0, np.abs(final).max()) * max(scale, 1.0), \
        'the components do not add up to the model output'
    return components, final


def component_labels(keys):
    return {key: {SLOPE: 'linear slope (w x)', BIAS: 'linear bias (b)'}.get(key, f'ladder {key}')
            for key in keys}


def component_colors(keys):
    ladders = [k for k in keys if k not in (SLOPE, BIAS)]
    palette = matplotlib.colormaps['viridis'](np.linspace(0.1, 0.85, max(len(ladders), 1)))
    colors = {SLOPE: GREY, BIAS: '#a56eff'}
    colors.update({key: palette[i] for i, key in enumerate(ladders)})
    return colors


def chosen_total(components, chosen):
    """The sum of the chosen components (zeros if none is chosen)."""
    total = np.zeros(len(next(iter(components.values()))))
    for key in components:
        if key in chosen:
            total = total + components[key]
    return total


def draw_chosen_sum(ax_sum, ax_res, data, components, chosen, y_range):
    """Draws each chosen component thinly and their sum thickly against the true function on
    `ax_sum`, and the residual of the sum against the true function on `ax_res`. With more than
    12 chosen components they get one legend entry together."""
    x, truth = data['x_grid'], data['f_grid']
    labels, colors = component_labels(components), component_colors(components)
    many = len(chosen) > 12
    ax_sum.plot(x, truth, 'k--', lw=2.0, label='true function', zorder=5)
    for i, key in enumerate([k for k in components if k in chosen]):
        ax_sum.plot(x, components[key], color=colors[key], lw=1.1, alpha=0.85,
                    label=('chosen components (thin)' if i == 0 else None) if many else labels[key])
    total = chosen_total(components, chosen)
    ax_sum.plot(x, total, color=RED, lw=3.0, zorder=6,
                label='sum of the chosen' if chosen else 'sum of the chosen (nothing: 0)')
    ax_res.plot(x, truth - total, color=RED, lw=1.8, label='true - sum of the chosen')
    ax_res.axhline(0, color=LIGHT_GREY, lw=0.8)
    for ax in (ax_sum, ax_res):
        fit_view(ax, y_range, span=truth_span(data))


def selection_lines(data, components, chosen, final):
    """Two lines about the sum of the chosen components: which they are, and its error against
    the true function (RMSE divided by the std of the true function on the plotting grid, with
    a note if the selection is the complete model)."""
    total = chosen_total(components, chosen)
    labels = component_labels(components)
    names = [labels[k] for k in components if k in chosen]
    error = math.sqrt(np.mean((total - data['f_grid']) ** 2)) / float(np.std(data['f_grid']))
    complete = ' This is the complete model: the sum is the network\'s own output.' \
        if set(chosen) == set(components) else ''
    return [f"Sum of {len(names)} of {len(components)} components: "
            + (', '.join(names) if names else 'nothing (the sum is 0)'),
            f"Error of the sum against the true function (NRMSE): {error_text(error)}.{complete}"]


def plot_ladders(model, data, shared_scale=False, y_range='everything', chosen=None,
                 mode='chosen sum'):
    """Draws a trained CoFrNet's terms on the plotting grid, in the units of y: one panel per
    ladder (blue if chosen, grey if not), then a reconstruction and the residual against the true
    function. Returns the figure.

    The reconstruction (`mode`) is, by default, the **sum of the chosen components**: `chosen` is
    a set of the keys of `cofrnet_components` (the slope and bias of the linear path and the
    ladder numbers; None means all of them), each drawn thinly and their sum thickly. With
    `mode='add in order'` it is instead the linear term to which the ladders are added one by one.

    Each ladder panel has its own y scale, so that the shape of a small ladder is visible; its
    title gives the weight, the range and its size relative to the largest ladder. With
    `shared_scale`, all ladder panels use one scale instead. See `fit_view` for `y_range`.

    Raises:
        ValueError: If the model has no continued fractions (width or depth 0)."""
    if not model.has_cont_frac:
        raise ValueError('the model has no ladders: width and depth must be at least 1')
    components, final = cofrnet_components(model, data)
    chosen = set(components) if chosen is None else set(chosen)
    x, truth = data['x_grid'], data['f_grid']
    width = model.width
    ladders = np.stack([components[w] for w in range(width)], axis=1)       # in the units of y
    direct = components[SLOPE] + components[BIAS]

    columns = min(width, 3)
    rows = math.ceil(width / columns)
    fig = new_figure(FIG_WIDTH, 3.0 * rows + 6.8)
    grid = fig.add_gridspec(rows + 2, columns, height_ratios=[1.0] * rows + [1.15, 0.8])
    ranges = np.nan_to_num(np.ptp(ladders, axis=0))
    largest = ranges.max() or 1.0
    shared_low, shared_high = np.nanmin(ladders), np.nanmax(ladders)
    shared_pad = VIEW_PAD * ((shared_high - shared_low) or 1.0)
    for w in range(width):
        ax = fig.add_subplot(grid[w // columns, w % columns])
        y = ladders[:, w]
        ax.plot(x, y, color=COLORS['cap'] if w in chosen else LIGHT_GREY, lw=1.5)
        ax.axhline(0, color=LIGHT_GREY, lw=0.8)
        if shared_scale:
            ax.set_ylim(shared_low - shared_pad, shared_high + shared_pad)
        else:
            fit_view(ax, y_range, min_height=0.02 * largest)    # a small ladder is not magnified
        weight = format_number(model.linear_output.weight[0, w].item())
        ax.set_title(f'ladder {w}, weight {weight}' + ('' if w in chosen else ' (not chosen)') + '\n'
                     f'range {format_number(np.nanmin(y))} to {format_number(np.nanmax(y))} '
                     f'({100 * ranges[w] / largest:.0f}% of largest)', fontsize=FS_NOTE, loc='left')

    ax = fig.add_subplot(grid[rows, :])
    ax_res = fig.add_subplot(grid[rows + 1, :])
    if mode == 'chosen sum':
        draw_chosen_sum(ax, ax_res, data, components, chosen, y_range)
        ax.set(title='Reconstruction: the sum of the chosen components (thin) is the thick red line',
               xlabel='x', ylabel='y')
        ax_res.set(title='Residual of the chosen sum against the true function', xlabel='x',
                   ylabel='residual')
    else:
        ax.plot(x, truth, 'k--', lw=1.5, label='true function', zorder=5)
        ax.plot(x, direct, color=GREY, lw=1.5, label='linear term only')
        running = direct.copy()
        colors = matplotlib.colormaps['viridis'](np.linspace(0.1, 0.85, max(width, 1)))
        scale = np.ptp(data['f_grid']) or 1.0
        for w in range(width):     # only ladders that change the curve noticeably are named
            running = running + ladders[:, w]
            matters = np.ptp(ladders[:, w]) > 0.05 * scale
            ax.plot(x, running, color=colors[w], lw=1.2 if matters else 0.8,
                    alpha=0.9 if matters else 0.4, label=f'+ ladder {w}' if matters else None)
        ax.plot(x, final, color=RED, lw=2, ls=':', label='final output', zorder=6)
        fit_view(ax, y_range, span=truth_span(data))
        ax.set(title='Reconstruction: the linear term, then each ladder added in turn',
               xlabel='x', ylabel='y')
        ax_res.plot(x, truth - direct, color=GREY, lw=1.2, label='true - linear term')
        ax_res.plot(x, truth - final, color=RED, lw=1.5, label='true - final output')
        ax_res.axhline(0, color=LIGHT_GREY, lw=0.8)
        fit_view(ax_res, y_range, span=truth_span(data))
        ax_res.set(title='Residual against the true function', xlabel='x', ylabel='residual')
    for a in (ax, ax_res):
        title = a.get_title()
        a.set_title('')
        a.set_title(title, loc='left', fontsize=FS_TITLE, fontweight='bold')
    polish(fig)
    fig.tight_layout()
    bottom = legend_below(fig, ax_res, [ax, ax_res], ncol=3)
    add_range_notes(fig, bottom - 0.08 / fig.get_figheight(), y_range)
    return fig


# --- The continued fractions of a CoFrNet, printed ----------------------------------------------
# What the module computes for one ladder, from `continuants` and `cont_frac` (b is None):
#     K_d = 1,  K_{d-1} = a_{d-1},  K_k = a_k K_{k+1} + s K_{k+2},   CF = K_1 / K_0,
# which is the nested fraction CF = 1 / (a_0 + s / (a_1 + s / (a_2 + ... + s / a_{d-1}))), with
# s = sign = +1 or -1. There is no term outside the first fraction.
# The partial denominators a_k come from the affine u_k = w_k x + b_k (a row of `linear_den`):
# a_k = u_k without a reparameterization, and R_k + margin + softplus(u_k) for 'gershgorin_spd',
# R_k being the Gershgorin radius. The model is y_hat(x) = linear_direct(x) + sum_w o_w CF_w(x) in
# the standardized units of y, with CF_w clamped to its training range at evaluation if clipping is on.

def ladder_terms(model):
    """Everything that is printed about the continued fractions of a CoFrNet, read from its
    parameters in float64: `sign`, the kind of partial denominator (`'raw'` or `'spd'`)
    with its `margin` and `offsets` (R_k + margin per level), the `division` option as a dict or
    None, `direct_weight` and `direct_bias`, and per ladder its `output_weight`, level `weight`s
    and `bias`es, and `clip` (the range of the evaluation clamp, or None).

    Raises:
        ValueError: If the model has no continued fractions."""
    if not model.has_cont_frac:
        raise ValueError('the model has no ladders: width and depth must be at least 1')
    width, depth = model.width, model.depth
    weight = model.linear_den.weight.detach().double().numpy()[:, 0].reshape(width, depth)
    bias = model.linear_den.bias.detach().double().numpy().reshape(width, depth)
    output = model.linear_output.weight.detach().double().numpy()[0]
    reparam = model.a_reparam
    kind = 'raw' if reparam is None else {'gershgorin_spd': 'spd'}[reparam.name]
    margin = None if reparam is None else float(reparam.margin)
    offsets = None if reparam is None else gershgorin_radii(depth).double().numpy() + margin
    clip = None
    if model.clip:
        clip = list(zip(model.clipper.min.double().numpy(), model.clipper.max.double().numpy()))
    return dict(
        width=width, depth=depth, sign=int(model.sign), kind=kind, margin=margin, offsets=offsets,
        division=None if model.division is None else model.division.to_dict(),
        direct_weight=float(model.linear_direct.weight.detach()[0, 0]),
        direct_bias=float(model.linear_direct.bias.detach()[0]),
        ladders=[dict(output_weight=float(output[w]), weight=weight[w], bias=bias[w],
                      clip=None if clip is None else (float(clip[w][0]), float(clip[w][1])))
                 for w in range(width)])


def _affine(weight, bias, tex):
    """`w x + b` with the sign of b written as an operator."""
    x = '\\,x' if tex else '*x'
    return (f"{format_number(weight, tex)}{x} {'+' if bias >= 0 else '-'} "
            f"{format_number(abs(bias), tex)}")


def _nested(depth, sign, leaf, tex):
    """The nested fraction 1/(a_0 + s/(a_1 + ...)) with `leaf(k)` as the text of a_k."""
    inner = leaf(depth - 1)
    for k in range(depth - 2, -1, -1):
        op = '+' if sign > 0 else '-'
        inner = f'{leaf(k)} {op} \\dfrac{{1}}{{{inner}}}' if tex else f'{leaf(k)} {op} 1/({inner})'
    return f'\\dfrac{{1}}{{{inner}}}' if tex else f'1/({inner})'


def level_text(terms, w, k):
    """The definition of the partial denominator a_k of ladder w, in plain text."""
    ladder = terms['ladders'][w]
    u = _affine(ladder['weight'][k], ladder['bias'][k], tex=False)
    if terms['kind'] == 'raw':
        return f'a{k}(x) = {u}'
    return f"a{k}(x) = {format_number(terms['offsets'][k])} + softplus({u})"


def ladder_text(terms, w):
    """The continued fraction of ladder w as plain text that can be copied: the nested fraction
    in the symbols a0, a1, ..., the definition of every a_k with its numbers, the output weight
    and the clamp."""
    ladder, depth = terms['ladders'][w], terms['depth']
    lines = [f"ladder {w}: output weight o{w} = {format_number(ladder['output_weight'])}",
             f"  CF{w}(x) = {_nested(depth, terms['sign'], lambda k: f'a{k}', tex=False)}"]
    lines += [f'  {level_text(terms, w, k)}' for k in range(depth)]
    if ladder['clip'] is not None:
        lines.append(f"  at evaluation CF{w} is clamped to "
                     f"[{format_number(ladder['clip'][0])}, {format_number(ladder['clip'][1])}]")
    return '\n'.join(lines)


def division_note(terms):
    """How the division by K_0 is protected, in words, or why it is not."""
    division = terms['division']
    if division is None:
        return ('The division is exact: the partial denominators are reparameterized so that K_0 '
                'cannot reach 0.')
    return (f"The fractions are exact where |K_0| >= epsilon = {format_number(division['epsilon'])}. "
            f"Where |K_0| < epsilon the divide is protected by '{division['name']}': 1/K_0 is "
            f"replaced by 1/(sign(K_0) epsilon), with sign(0) = +1.")


def model_head_text(terms, data):
    """The formula of y_hat, the conventions and the division note, as lines of plain text."""
    head = [
        f"y_hat(x) = {_affine(terms['direct_weight'], terms['direct_bias'], tex=False)}"
        f" + sum over w of o_w * CF_w(x)    (standardized units)",
        f"y(x) = {format_number(data['y_std'])} * y_hat(x) {'+' if data['y_mean'] >= 0 else '-'} "
        f"{format_number(abs(data['y_mean']))}    (units of y)",
        f"CF_w(x) = K1/K0 = 1/(a0 + s/(a1 + s/(... + s/a{terms['depth'] - 1}))) with s = {terms['sign']:+d}; "
        f"K_d = 1, K_(d-1) = a_(d-1), K_k = a_k K_(k+1) + s K_(k+2)",
        division_note(terms)]
    if terms['kind'] != 'raw':
        head.append(f"a_k is reparameterized ('gershgorin_{terms['kind']}', margin "
                    f"{format_number(terms['margin'])}): the w and b printed are the raw affine "
                    f"u_k = w x + b before it.")
    return head


def model_text(terms, data):
    """The whole model as plain text: the formula of y_hat, the conventions, and every ladder."""
    return ('\n'.join(model_head_text(terms, data)) + '\n\n'
            + '\n\n'.join(ladder_text(terms, w) for w in range(terms['width'])))


def ladder_latex(terms, w):
    """The continued fraction of ladder w as LaTeX (for MathJax): the nested fraction in the
    symbols a_k, followed by their definitions."""
    ladder, depth, kind = terms['ladders'][w], terms['depth'], terms['kind']

    def definition(k):
        u = _affine(ladder['weight'][k], ladder['bias'][k], tex=True)
        if kind == 'raw':
            return f'a_{{{k}}} &= {u}'
        return (f"a_{{{k}}} &= {format_number(terms['offsets'][k], True)} + "
                f"\\operatorname{{softplus}}\\left({u}\\right)")

    fraction = f"\\mathrm{{CF}}_{{{w}}}(x) = {_nested(depth, terms['sign'], lambda k: f'a_{{{k}}}', tex=True)}"
    return (f'$${fraction}$$$$\\begin{{aligned}} ' + ' \\\\ '.join(definition(k) for k in range(depth))
            + ' \\end{aligned}$$')


def model_latex(terms, data):
    """The whole model as LaTeX: y_hat as the linear path plus each ladder times its output
    weight, and the conversion to the units of y."""
    tn = lambda v: format_number(v, True)
    rows = [f"\\hat y(x) &= {_affine(terms['direct_weight'], terms['direct_bias'], tex=True)}"]
    for w, ladder in enumerate(terms['ladders']):
        o = ladder['output_weight']
        rows.append(f"&\\quad {'+' if o >= 0 else '-'}\\; {tn(abs(o))}\\,\\mathrm{{CF}}_{{{w}}}(x)")
    conversion = (f"y(x) = {tn(data['y_std'])}\\,\\hat y(x) {'+' if data['y_mean'] >= 0 else '-'} "
                  f"{tn(abs(data['y_mean']))}")
    return '$$\\begin{aligned} ' + ' \\\\ '.join(rows) + ' \\end{aligned}$$$$' + conversion + '$$'


# --- Widgets ------------------------------------------------------------------------------------

def _model_seed_boxes(w, results, best, observe):
    """Model and seed dropdowns that keep each other consistent; `observe` is called on changes."""
    style = {'description_width': '70px'}
    names = list(results)
    model_box = w.Dropdown(options=names, description='Model', style=style, layout=w.Layout(width='200px'))
    seed_box = w.Dropdown(options=list(range(len(results[names[0]]))), value=best[names[0]],
                          description='Seed', style=style, layout=w.Layout(width='200px'))

    def choose_model(_=None):
        seed_box.unobserve(observe, 'value')
        seed_box.options = list(range(len(results[model_box.value])))
        seed_box.value = best[model_box.value]
        seed_box.observe(observe, 'value')
        observe()

    model_box.observe(choose_model, 'value')
    seed_box.observe(observe, 'value')
    return model_box, seed_box


def titled(container, titles):
    """Sets the headers of a Tab or Accordion. `set_title` works in every ipywidgets version;
    the `titles` argument exists only in version 8, and Colab may have an older one, where the
    headers would be blank."""
    for i, title in enumerate(titles):
        container.set_title(i, title)
    return container


def build_architecture_view(out):
    """The Architecture tab: pick a model and a seed to see its continued fractions printed with
    the model's numbers (see `ladder_terms`): the whole model, one collapsible section per ladder,
    and the plain text to copy."""
    import ipywidgets as w

    results, data, best = out['results'], out['data'], best_seeds(out['results'])
    view = w.Output(layout=w.Layout(overflow='auto'))
    intro = w.HTML(
        'Each ladder is printed as the nested fraction the model computes, '
        '<code>CF = 1/(a<sub>0</sub> + s/(a<sub>1</sub> + s/(&hellip; + s/a<sub>d-1</sub>)))</code> '
        'with <code>s = &plusmn;1</code>, followed by each <code>a<sub>k</sub></code> written out in '
        '<code>x</code> with the trained numbers (rounded for display). There is no term outside '
        'the first fraction.')

    def refresh(_=None):
        name, seed = model_box.value, seed_box.value
        run_ = results[name][seed]
        with view:
            clear_output(wait=True)
            show_text(run_summary(out, name, seed))
            if run_['diverged']:
                show_text('This run diverged, so there is nothing to show.')
                return
            model = run_['model']
            fit_clip_range(model, data)
            terms = ladder_terms(model)
            sign = '+' if terms['sign'] > 0 else '-'
            notes = w.HTML(
                f"<b>Conventions.</b> s = {terms['sign']:+d}; K<sub>d</sub> = 1, "
                f"K<sub>d-1</sub> = a<sub>d-1</sub>, K<sub>k</sub> = a<sub>k</sub> K<sub>k+1</sub> "
                f"{sign} K<sub>k+2</sub>, CF = K<sub>1</sub>/K<sub>0</sub>. {division_note(terms)}"
                + ('' if terms['kind'] == 'raw' else
                   f" The partial denominators are reparameterized (R<sub>k</sub> is the Gershgorin "
                   f"radius, margin {format_number(terms['margin'])}), so w and b below are the raw "
                   f"affine u = w x + b before it."))
            if in_colab():
                # Colab does not run MathJax on widgets, so show the plain text instead.
                box = lambda tex, plain: w.HTML(
                    f'<pre style="margin:0;white-space:pre-wrap">{html.escape(plain)}</pre>',
                    layout=w.Layout(overflow='auto', width='100%'))
            else:
                box = lambda tex, plain: w.HTMLMath(tex, layout=w.Layout(overflow='auto', width='100%'))
            sections = [box(ladder_latex(terms, lad), ladder_text(terms, lad))
                        for lad in range(terms['width'])]
            titles = [f"ladder {lad}: o = {format_number(l['output_weight'])}"
                      + ('' if l['clip'] is None else
                         f", clamped to [{format_number(l['clip'][0])}, {format_number(l['clip'][1])}]")
                      for lad, l in enumerate(terms['ladders'])]
            accordion = titled(w.Accordion(sections, selected_index=None), titles)
            text = w.Textarea(model_text(terms, data), layout=w.Layout(width='100%', height='320px'))
            text_section = titled(w.Accordion([text], selected_index=None), ['Plain text (to copy)'])
            formula = box(model_latex(terms, data), '\n'.join(model_head_text(terms, data)[:2]))
            display(w.VBox([formula, notes, accordion, text_section]))

    model_box, seed_box = _model_seed_boxes(w, results, best, refresh)
    refresh()
    box = w.VBox([intro, w.HBox([model_box, seed_box]), view])
    box.controls = dict(model=model_box, seed=seed_box, view=view)
    return box


def build_inspector(out):
    """The Parameters tab: pick a model, a seed and a parameter to see a table of every parameter
    and buffer and the values of the chosen one, as numbers. Returns an ipywidgets box."""
    import ipywidgets as w

    results, best = out['results'], best_seeds(out['results'])
    param_box = w.Dropdown(description='Parameter', style={'description_width': '70px'},
                           layout=w.Layout(width='360px'))
    view = w.Output()

    def refresh(_=None):
        name, seed = model_box.value, seed_box.value
        run_ = results[name][seed]
        labels = [] if run_['diverged'] else list(parameter_views(run_['model']))
        if list(param_box.options) != labels:
            param_box.unobserve(refresh, 'value')
            keep = param_box.value
            param_box.options = labels
            param_box.value = keep if keep in labels else (labels[0] if labels else None)
            param_box.observe(refresh, 'value')
        with view:
            clear_output(wait=True)
            show_text(run_summary(out, name, seed))
            if run_['diverged']:
                show_text('This run diverged, so there are no trained parameters.')
                return
            show_table(['name', 'shape', 'size', 'kind'], parameter_rows(run_['model']))
            values = parameter_views(run_['model'])[param_box.value]
            den = param_box.value.startswith('linear_den')
            show_table([('ladder \\ level' if den else 'row \\ column'), *map(str, range(values.shape[1]))],
                       [[str(i), *[format_number(v) for v in row]] for i, row in enumerate(values)],
                       caption=f"{param_box.value}, shape {tuple(values.shape)}" + (
                           ": row w, column k is the weight or bias of the level a_k of ladder w"
                           if den else ''))

    model_box, seed_box = _model_seed_boxes(w, results, best, refresh)
    param_box.observe(refresh, 'value')
    refresh()
    box = w.VBox([w.HTML('Choose a model, a seed and a parameter. For a CoFrNet, '
                         '<code>linear_den</code> is shown as (width, depth).'),
                  w.HBox([model_box, seed_box, param_box]), view])
    box.controls = dict(model=model_box, seed=seed_box, parameter=param_box, view=view)
    return box


def build_ladder_view(out, y_range='everything'):
    """The CoFrNet ladders tab: pick a model and a seed, then which components (the slope, the
    bias and each ladder) to add up. The figure is `plot_ladders`; nothing is retrained. The
    selection is kept when the model or seed changes to one with the same components, and is
    reset to all when they differ. Returns an ipywidgets box with `controls`."""
    import ipywidgets as w

    results, data, best = out['results'], out['data'], best_seeds(out['results'])
    mode_box = w.Dropdown(options=SUM_MODES, value=SUM_MODES[0], description='Reconstruction',
                          style={'description_width': '110px'}, layout=w.Layout(width='330px'))
    shared_box = w.Checkbox(False, description='Same y scale for all ladders', indent=False)
    view = w.Output()
    selector = w.VBox([])
    state = dict(keys=None, boxes={}, chosen=set(), busy=False)

    def rebuild_selector(keys, labels):
        """New checkboxes for `keys`, all chosen."""
        state.update(keys=tuple(keys), chosen=set(keys))
        if len(keys) <= 16:
            boxes = {k: w.Checkbox(True, description=labels[k], indent=False,
                                   layout=w.Layout(width='auto', margin='0 14px 0 0')) for k in keys}
            for k, box in boxes.items():
                box.observe(lambda change, k=k: on_check(k, change['new']), 'value')
            state['boxes'] = boxes
            holder = w.Box(list(boxes.values()), layout=w.Layout(flex_flow='row wrap'))
        else:
            picker = w.SelectMultiple(options=[(labels[k], k) for k in keys], value=tuple(keys),
                                      rows=10, layout=w.Layout(width='320px'))
            picker.observe(lambda change: on_pick(change['new']), 'value')
            state['boxes'] = {'picker': picker}
            holder = picker
        selector.children = [holder]

    def set_chosen(keys):
        state['busy'] = True
        state['chosen'] = set(keys)
        if 'picker' in state['boxes']:
            state['boxes']['picker'].value = tuple(k for k in state['keys'] if k in state['chosen'])
        else:
            for k, box in state['boxes'].items():
                box.value = k in state['chosen']
        state['busy'] = False
        refresh()

    def on_check(key, value):
        if not state['busy']:
            state['chosen'] = (state['chosen'] | {key}) if value else (state['chosen'] - {key})
            refresh()

    def on_pick(values):
        if not state['busy']:
            state['chosen'] = set(values)
            refresh()

    def refresh(_=None):
        name, seed = model_box.value, seed_box.value
        run_ = results[name][seed]
        with view:
            clear_output(wait=True)
            show_text(run_summary(out, name, seed))
            if run_['diverged']:
                show_text('This run diverged, so there is nothing to draw.')
                return
            model = run_['model']
            components, final = cofrnet_components(model, data)
            keys = list(components)
            if state['keys'] != tuple(keys):
                rebuild_selector(keys, component_labels(keys))     # different components: back to all
            show_figure(plot_ladders(model, data, shared_scale=shared_box.value, y_range=y_range,
                                     chosen=state['chosen'], mode=mode_box.value))
            show_text(*selection_lines(data, components, state['chosen'], final))

    def buttons():
        spec = [('all', lambda ks: ks), ('none', lambda ks: []),
                ('linear only', lambda ks: [k for k in ks if k in (SLOPE, BIAS)]),
                ('ladders only', lambda ks: [k for k in ks if k not in (SLOPE, BIAS)])]
        row = []
        for label, pick in spec:
            button = w.Button(description=label, layout=w.Layout(width='auto'))
            button.on_click(lambda _, pick=pick: set_chosen(pick(list(state['keys']))))
            row.append(button)
        return w.HBox(row)

    model_box, seed_box = _model_seed_boxes(w, results, best, refresh)
    mode_box.observe(refresh, 'value')
    shared_box.observe(refresh, 'value')
    refresh()
    intro = ('A CoFrNet\'s output is a sum: the slope and the bias of the linear path, and each '
             'ladder\'s continued fraction times its weight. <b>Choose which terms to add up</b>. '
             'Each chosen term is drawn thinly and their sum thickly against the true function, '
             'with the residual below. With every term chosen, the sum is the network\'s output. '
             'Top: each ladder on its own y scale (grey if not chosen).')
    box = w.VBox([w.HTML(intro), w.HBox([model_box, seed_box, mode_box, shared_box]),
                  w.HTML('<b>Add up these components:</b>'), selector, buttons(), view])
    box.controls = dict(model=model_box, seed=seed_box, selector=selector, view=view, state=state,
                        set_chosen=set_chosen, mode=mode_box, shared_scale=shared_box)
    return box


def build_views(out, y_range='everything'):
    """Builds the tabs shown after training: Architecture, CoFrNet ladders and Parameters.
    Returns an ipywidgets Tab with the views in that order. Each view starts from the best seed of
    its model (the lowest noisy test NRMSE) and has dropdowns to choose another. `y_range` is one
    of `Y_RANGES` (see `fit_view`)."""
    import ipywidgets as w

    tabs = w.Tab(children=[build_architecture_view(out), build_ladder_view(out, y_range),
                           build_inspector(out)])
    return titled(tabs, ('Architecture', 'CoFrNet ladders', 'Parameters'))


def build_ui():
    """Builds the interactive controls (ipywidgets). Returns (box, controls, button, output):
    `controls` maps option names to widgets, and clicking `button` trains and shows the result
    in `output`. The parameter counts above the button update as the sizes change."""
    import ipywidgets as w

    d = DEFAULTS
    style = {'description_width': '110px'}
    lay = w.Layout(width='360px')
    c = dict(
        function=w.Dropdown(options=[(v['label'], k) for k, v in FUNCTIONS.items()],
                            description='Function', style=style, layout=w.Layout(width='560px')),
        width=w.IntSlider(d['width'], min=1, max=10, description='CoFrNet width', style=style,
                          layout=lay),
        depth=w.IntSlider(d['depth'], min=1, max=10, description='CoFrNet depth', style=style,
                          layout=lay),
        steps=w.IntSlider(d['steps'], min=500, max=10000, step=500, description='Steps',
                          style=style, layout=lay),
        lr=w.FloatLogSlider(d['lr'], base=10, min=-4, max=-1.5, step=0.1,
                            description='CoFrNet lr', style=style, layout=lay,
                            readout_format='.1e'),
        seeds=w.IntSlider(d['seeds'], min=1, max=10, description='Seeds', style=style,
                          layout=lay),
        clip=w.Checkbox(d['clip'], description='Clip CoFrNet outputs at evaluation',
                        indent=False),
        noise=w.FloatSlider(d['noise'], min=0.0, max=0.5, step=0.05, description='Noise std',
                            style=style, layout=lay),
        y_range=w.Dropdown(options=list(Y_RANGES), value=Y_RANGES[0], description='y range',
                           style=style, layout=lay),
        n_train=w.IntSlider(d['n_train'], min=100, max=5000, step=100,
                            description='Train points', style=style, layout=lay),
    )
    models = {name: w.Checkbox(True, description=name, indent=False,
                               layout=w.Layout(width='90px'))
              for name in VARIANTS}
    c['models'] = models
    button = w.Button(description='Train and compare', button_style='primary', icon='play',
                      layout=w.Layout(width='200px'))
    output = w.Output()
    counts = w.HTML()

    def update_counts(_=None):
        counts.value = format_param_counts(width=c['width'].value, depth=c['depth'].value,
                                           clip=c['clip'].value)

    for key in ('width', 'depth', 'clip'):
        c[key].observe(update_counts, 'value')
    update_counts()

    state = {'result': None}

    def settings():
        s = {k: v.value for k, v in c.items() if k not in ('models', 'y_range')}
        s['models'] = [name for name, box in models.items() if box.value]
        return s

    def on_click(_):
        s = settings()
        button.disabled = True
        with output:
            clear_output(wait=True)
            try:
                if not s['models']:
                    print('Select at least one model.')
                    return
                function = s.pop('function')
                names = s.pop('models')
                print(f"Training {len(names) * s['seeds']} runs of {s['steps']} steps "
                      f"(about {len(names) * s['seeds'] * s['steps'] * 0.0005:.0f} s on a "
                      f"laptop CPU)...")
                state['result'] = run(function, names, **s)
                draw_results()
            finally:
                button.disabled = False

    def draw_results(_=None):
        """Draws the last result; changing the y range redraws it without training again."""
        if state['result'] is None:
            return
        with output:
            clear_output(wait=True)
            show(state['result'], c['y_range'].value)
            display(build_views(state['result'], c['y_range'].value))

    c['y_range'].observe(draw_results, 'value')
    button.on_click(on_click)
    box = w.VBox([
        c['function'],
        w.HBox([w.Label('Models:', layout=w.Layout(width='60px'))] + list(models.values())),
        w.HBox([w.VBox([c['width'], c['depth'], c['lr'], c['clip']]),
                w.VBox([c['steps'], c['seeds']])]),
        titled(w.Accordion([w.VBox([c['noise'], c['n_train']])]), ('Data options',)),
        counts, w.HBox([button, c['y_range']]), output])
    box.settings = settings
    return box, c, button, output


def interactive():
    """Displays the interactive controls in a notebook."""
    display(build_ui()[0])
