# AGENTS.md

Guidance for AI coding agents working in this repository. Humans: see [CONTRIBUTING.md](CONTRIBUTING.md).

## Layout
- `core/`: the installable `cofrnet` package (`core/src/cofrnet/`) and its tests (`core/tests/`).
- `scripts/check_license_headers.py`: the license-header check (pre-commit hook `license-headers` and a CI job).
- `examples/tabular/`, `examples/univariate/` (a notebook with `helpers.py`), `examples/nanogpt/`: example applications. They import `cofrnet` and contain no continued fraction code of their own.

## Setup and tests
```sh
uv venv --python 3.12 && source .venv/bin/activate
uv pip install -e "./core[test]"
pytest core/tests          # a passing run reports 12 skipped tests; that is expected
```
The univariate example has plot checks (ranges, legibility, printed formulas) that are kept locally and not in the repository, so a fresh clone does not have them. The models are trained on `[-3, 3]` and the plots cover that range only. Keep figures at most `FIG_WIDTH` = 9.6 inches wide and text at least `FS_NOTE` = 9 pt. The notebook's first code cell is a setup cell for Google Colab (guarded by `'google.colab' in sys.modules`, so it does nothing elsewhere). It installs `cofrnet` from `IBM/CoFrNets@main` and downloads `helpers.py` from there, so `helpers.py` must keep working with the `cofrnet` on `main`, and the Colab badges (notebook, root README, example README) must keep pointing at `IBM/CoFrNets`. The plots in `examples/univariate/helpers.py` are `matplotlib.figure.Figure` objects shown with `show_figure`, not made through pyplot: pyplot inside widget callbacks gave blank or half-drawn figures in a live JupyterLab kernel, and tests with the Agg backend do not show that, so check changes to the display path in a real notebook.
CI runs the same tests on Python 3.10 (the minimum in `core/pyproject.toml`), 3.11 and 3.12, executes the univariate notebook on 3.10 and 3.12, and runs the license-header check and a detect-secrets scan. Run `pre-commit install` once so the hook runs on commit.

## Rules that are easy to get wrong
- **Sign-off:** every commit needs a `Signed-off-by` line from the human contributor (DCO). See "AI-assisted contributions" in CONTRIBUTING.md.
- **Secrets:** if detect-secrets flags something new, remove it or audit it with `detect-secrets audit .secrets.baseline`. Do not edit `.secrets.baseline` by hand.
- **Stable names:** the `CoFrNet` parameter and buffer names (`linear_direct`, `linear_den`, `linear_num`, `linear_output`, `clipper.min`, `clipper.max`) and the `(width, depth)` layout of `linear_den`/`linear_num` are public API, because saved checkpoints depend on them. Do not rename or reorder them.
- **Deliberate quirks:** `LogExp` at exactly `K0 = 0` or `K1 = 0`, and the `backward='custom'` gradient where the division is capped (a surrogate), are documented in `division.py` and `_custom_grad.py`. They are kept so published results reproduce. Do not "fix" them without being asked.
- **License headers:** every `.py` file outside `examples/nanogpt/` has `# SPDX-License-Identifier: Apache-2.0` in its first lines, below a copyright line (`# Copyright IBM Corp. 2026` for ours); `scripts/check_license_headers.py` enforces the identifier only. New Python files need it. Only `.py` files carry the header, not YAML or TOML.
- **Community files:** `CODE_OF_CONDUCT.md`, `MAINTAINERS.md`, `SECURITY.md` and `CHANGELOG.md` follow the IBM `repo-template`. The public home is github.com/ibm/cofrnets. 
- **Licenses:** the repository is Apache 2.0, except `examples/nanogpt/`, which is adapted from nanoGPT and stays MIT. Keep `examples/nanogpt/LICENSE`. `core/LICENSE` must stay identical to the root `LICENSE`, and `core/pyproject.toml` needs `setuptools>=77` for its `license` field.
- **nanoGPT files:** `train.py`, `sample.py`, `configurator.py`, the `prepare.py` files and `config/train_shakespeare_char.py` come from nanoGPT. Keep changes to them minimal and listed in `examples/nanogpt/README.md`.
- **Dependencies:** `core` depends only on `torch`. Do not add dependencies to it for convenience.

## Keeping this file current
Update `AGENTS.md` in the same change as any consequential change to the repository that makes something here wrong or incomplete. That includes changes to the setup or test commands, the layout, the license arrangement, the CI or pre-commit checks, the DCO or contribution rules, the stable names listed above, and any quirk that is fixed or newly kept on purpose. Remove rules that no longer apply, and keep the file short; link to `CONTRIBUTING.md` and the code docs rather than copying them.

## Before finishing
Run `pytest core/tests`, and run `pre-commit run --all-files` if you touched anything. Say plainly in your summary what you ran and what you did not.
