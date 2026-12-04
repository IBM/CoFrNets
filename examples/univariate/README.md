# CoFrNets on Univariate Functions

An interactive notebook that fits CoFrNets to three one-dimensional functions and compares three
ways of keeping the division in a continued fraction well behaved (`cap`, `logexp`, `spd`; see the
table in the notebook). It runs on a CPU; the default comparison takes under a minute.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/IBM/CoFrNets/blob/main/examples/univariate/univariate_variants.ipynb)

| File | Contents |
|---|---|
| [`univariate_variants.ipynb`](univariate_variants.ipynb) | the notebook, with widgets and things to try |
| [`helpers.py`](helpers.py) | data, models, training, plots and widgets, all plain PyTorch |

## Usage

**In Google Colab:** press the badge above and run the cells. The first cell installs `cofrnet` from this repository and downloads `helpers.py`; it does nothing outside Colab.

**Locally:**

```sh
# from the repository root
uv venv --python 3.12
source .venv/bin/activate        # on Windows: .venv\Scripts\activate
uv pip install -e ./core
uv pip install -r examples/univariate/requirements.txt
cd examples/univariate
jupyter lab univariate_variants.ipynb
```

Choose the options and press **Train and compare**. The parameter count of each model is shown
above the button before anything is trained.

| Option | Default | Meaning |
|---|---|---|
| Function | 2-level continued fraction | `z1 + 1/(z2 + 1)`, `sin(z1)` or `z1 / (z2 + 1/(z3 + 1))`, with `z_i = w_i x` |
| Models | all three | the variants `cap`, `logexp`, `spd` |
| CoFrNet width, depth | 5, 5 | number of continued fractions and their depth |
| Steps, lr, seeds | 6000, 5e-3, 3 | full-batch Adam with MSE loss; number of initializations per model |
| Clip | on | clip each continued fraction's outputs at evaluation time to its training range |
| Noise std, train points | 0.1, 1000 | dataset parameters |
| y range | everything | `everything`, or zoom to the true fit; values outside a view get a triangle at its edge |

The notebook runs on Python 3.10, 3.11 and 3.12 (CI runs it on 3.10 and 3.12). The saved outputs
were produced with PyTorch 2.15, which needs Python 3.11 or newer; on Python 3.10 pip installs an
older PyTorch, so the numbers you get will differ slightly from the saved ones.

## What the results show

The figure shows the fits against the true function (dashed line) and the training data, with the
training loss curves below. The table gives the best, median and worst clean test NRMSE over the
seeds (NRMSE is RMSE divided by the standard deviation of the target; "clean" means with respect to
the noise-free function) and how many runs ended at the linear fit (less than 5% better than a
straight line fit). Three tabs follow for inspecting the models just trained:

- **Architecture:** each ladder as a continued fraction,
  `CF = 1/(a_0 + s/(a_1 + s/(... + s/a_{d-1})))` with `s = +1` or `-1` depending on the `sign`
  parameter, and every `a_k` written out as a function of `x` with the trained numbers. The plain
  text can be copied.
- **CoFrNet ladders:** the output is a sum of `linear_direct` (slope and bias) and one term per
  ladder. Choose which terms to add up; the chosen ones are drawn with thin lines and their sum with
  a thick line, with its residual and error against the true function.
- **Parameters:** a table of every parameter and buffer, and the values of the one you choose
  (`linear_den` has shape (width, depth)).

Each tab starts from the best seed of a model by noisy test NRMSE (so its numbers are optimistic;
the table reports all seeds) and has a dropdown for the others.

## Without a notebook

`helpers.run(...)` trains the models. `helpers.plot_results(result)` and
`helpers.plot_ladders(model, result['data'])` return figures, saved with `helpers.save_figure`
(200 dpi). In a notebook, `helpers.show(result)` displays the figure and the summary table; outside
a notebook it prints the table as text. The last cells of the notebook also train a single
`CoFrNet` by hand.
