# CoFrNet classifiers on tabular data

Trains a CoFrNet classifier on one of three UCI datasets:

| Name | Dataset | Rows | Features | Classes |
|---|---|---|---|---|
| `waveform` | [Waveform Database Generator (Version 1)](https://archive.ics.uci.edu/dataset/107/waveform+database+generator+version+1) | 5,000 | 21 | 3 |
| `magic` | [MAGIC Gamma Telescope](https://archive.ics.uci.edu/dataset/159/magic+gamma+telescope) | 19,020 | 10 | 2 |
| `credit` | [Default of Credit Card Clients](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients) | 30,000 | 23 | 2 |

The CoFrNet comes from the `cofrnet` package in [`../../core`](../../core); this example only
imports it (`from cofrnet import CoFrNet`) and contains no continued fraction code of its own.

## Usage

```sh
# from the repository root
uv pip install -e ./core
cd examples/tabular
uv pip install -r requirements.txt

python train.py --dataset=magic                    # 'spectral' preset
python train.py --dataset=magic --preset=logexp
python train.py --dataset=magic --width=0          # linear term only (logistic regression)
```

The dataset is downloaded to `data/` on first use. The data is split into train, validation and
test sets, and the features are standardized. The model from the epoch with the lowest
validation loss is evaluated on the test set and saved to `out/<dataset>-<preset>-w<width>/`
(`ckpt.pt` and `metrics.json`).

| Option | Default | Meaning |
|---|---|---|
| `--dataset` | (required) | `'waveform'`, `'magic'` or `'credit'` |
| `--preset` | `'spectral'` | a preset in `cofrnet.PRESETS`: `'logexp'` or `'spectral'` |
| `--width` | `5` | number of continued fraction ladders; 0 for the linear term only |
| `--depth` | `5` | depth of each continued fraction ladder |
| `--epochs` | `100` | number of passes over the training set |
| `--batch_size` | `256` | training batch size |
| `--lr` | `1e-2` | Adam learning rate |
| `--weight_decay` | `0` | Adam weight decay |
| `--val_frac`, `--test_frac` | `0.2`, `0.2` | fractions of the data held out for validation and test |
| `--seed` | `0` | seeds the split, the initialization and the batch order |
| `--device` | `'cpu'` | torch device |
| `--out_dir` | `out/<dataset>-<preset>-w<width>` | where to save the results |

## Results

Test accuracy (%) with the default options (width 5, depth 5, 100 epochs), mean ± std over seeds
0, 1 and 2. Linear is `--width=0`.

| Dataset | Linear | `logexp` | `spectral` |
|---|---|---|---|
| `waveform` | 86.7 ± 1.2 | 86.7 ± 1.2 | 86.4 ± 1.0 |
| `magic` | 79.1 ± 0.4 | 79.2 ± 0.5 | 86.9 ± 1.7 |
| `credit` | 81.2 ± 0.2 | 81.2 ± 0.1 | 81.9 ± 0.0 |
