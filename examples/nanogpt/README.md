# Language Modeling with Continued Fraction Generative Networks (CoFrGeNets)

This example shows how to use CoFrNets inside a transformer language model. The feed-forward (MLP)
sub-layer of each transformer block, its attention, or both can be replaced by CoFrNets, giving
CoFrGeNets: continued fraction generative networks that are parameter-efficient yet competitive
with the standard architecture. We show results with MLPs replaced below as that was the best
performing CoFrGeNet variant (CoFrGeNet-FNG) as reported in the relevant works. Note that one can
create hybrid models as well where only a subset of MLPs or attention layers are replaced for your
application which may lead to improved performance with still fewer parameters.

The CoFrNet comes from the `cofrnet` package in [`../../core`](../../core); this example only
imports it (`from cofrnet import CoFrNet`) and contains no continued fraction code of its own. The
training code builds on the nanoGPT training backbone (see [Acknowledgments](#acknowledgments)), but
the CoFrNet layers do not depend on it: [Using CoFrNets in your own model](#using-cofrnets-in-your-own-model)
shows how to use them with any backbone.

## CoFrGeNet layers

`CoFrNetMLP` computes `cofrnet(w1(x) * gate(wg(x)))`: a gated linear pre-mix from `n_embd` to
`mlp_expansion * n_embd`, followed by a CoFrNet back to `n_embd`.

`CoFrNetAttention` follows CAttnM from the CoFrGeNet paper. A CoFrNet maps each token's
embedding to `attn_cofrnet_width` features, a linear layer maps those to a score for each
position, and token `t`'s scores are masked to positions `0..t` and softmaxed to weight a linear
projection of the tokens. It has a single head and no query-key product.

Options (set in a config file or on the command line):

| Option | Default | Meaning |
|---|---|---|
| `mlp` | `'orig'` | `'orig'` (stock MLP) or `'cofrnet'` |
| `attn` | `'orig'` | `'orig'` (stock attention) or `'cofrnet'` |
| `cofrnet_preset` | `'logexp'` | a preset in `cofrnet.PRESETS`, for every CoFrNet: `'logexp'` or `'spectral'` |
| `cofrnet_width` | `5` | number of continued fraction ladders |
| `cofrnet_depth` | `5` | depth of each continued fraction ladder |
| `cofrnet_gate` | `'relu'` | pre-mix activation: `'relu'` or `'silu'` |
| `mlp_expansion` | `1.0` | pre-mix width as a multiple of `n_embd` (the stock MLP uses 4) |
| `attn_cofrnet_width` | `5` | number of continued fraction ladders in the attention |
| `attn_cofrnet_depth` | `5` | depth of each continued fraction ladder in the attention |
| `trunc_init` | `False` | truncated-normal init (at ±2 std) for Linear and Embedding weights |

## Using CoFrNets in your own model

The layers above are ordinary `nn.Module`s that map `(..., n_embd)` to `(..., n_embd)`, so they can
replace the corresponding sub-layers of any transformer. The simplest change swaps a block's MLP
for a CoFrNet of the same input and output size:

```python
from cofrnet import CoFrNet

class Block(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, 4, batch_first=True)
        # was: nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
        self.mlp = CoFrNet.from_preset('logexp', d, d, width=5, depth=5)

    def forward(self, x):
        h = self.ln1(x)
        x = x + self.attn(h, h, h, need_weights=False)[0]
        return x + self.mlp(self.ln2(x))
```

For `d = 64` this CoFrNet has 6,105 parameters, against 33,088 for the 4x-expansion MLP it replaces.
For the gated pre-mix used in the experiments below, copy `CoFrNetMLP` from [`model.py`](model.py).
`CoFrNetAttention` is likewise self-contained there. Points to keep in mind:

- Choose the preset with `CoFrNet.from_preset('logexp' | 'spectral', ...)`; see the
  [`core` README](../../core/README.md) for what they set.
- The experiments give the last layer of each residual branch GPT-2's scaled residual init (see
  `GPT.__init__` in `model.py`): for a CoFrNet these are `linear_direct` and `linear_output`.
- Under mixed precision, the `spectral` preset computes the continued fraction in at least float32.
  The `logexp` preset uses the input's dtype; pass `compute_dtype='float32'` to
  `CoFrNet.from_preset` to change that.

## Usage

```sh
# from the repository root
uv pip install -e ./core
cd examples/nanogpt
uv pip install -r requirements.txt

python data/shakespeare_char/prepare.py                       # downloads tinyshakespeare
python train.py config/train_shakespeare_char_cofrnet.py      # CoFrNet MLP
python sample.py --out_dir=out-shakespeare-char-cofrnet

python train.py config/train_shakespeare_char_cofrnet.py --cofrnet_preset=spectral \
    --out_dir=out-shakespeare-char-cofrnet-spectral
python train.py config/train_shakespeare_char.py              # stock MLP, for comparison

python train.py config/train_shakespeare_char_cofrnet_attn.py # CoFrNet attention
python sample.py --out_dir=out-shakespeare-char-cofrnet-attn
python train.py config/train_shakespeare_char_cofrnet_attn.py --mlp=cofrnet \
    --out_dir=out-shakespeare-char-cofrnet-attn-mlp            # CoFrNet attention and MLP
```

Options can be overridden on the command line as in nanoGPT (e.g. `--cofrnet_depth=3`).
On a CPU, add `--device=cpu --compile=False`.

## Shakespeare Results

5000 iterations of each config on one H100 (PyTorch 2.12, `torch.compile` on). The CoFrNet MLP
has no 4x expansion, so the CoFrNet models are smaller and the comparison is not
parameter-matched.

| Config | Parameters | Best val loss | Final val loss |
|---|---|---|---|
| NanoGPT (`train_shakespeare_char.py`) | 10.65M | 1.469 | 1.697 |
| CoFrGeNet-FNG, `logexp` | 6.29M | 1.470 | 1.481 |
| CoFrGeNet-FNG, `spectral` | 6.29M | 1.486 | 1.540 |

The checkpoint is saved at the best val loss. The stock model overfits the most. The `logexp`
CoFrNet reaches about the same best val loss as the stock model with 41% fewer parameters,
near the end of training. These are single runs (one seed each).

## GPT-2 (124M) on OpenWebText

Three configs train a GPT-2 (124M) sized model on OpenWebText. They follow nanoGPT's
`train_gpt2.py`: `batch_size=12`, `block_size=1024` and `gradient_accumulation_steps=5*8`
(about 0.5M tokens per iteration on 8 GPUs), 600000 iterations, eval every 1000 iterations.
Parameter counts exclude the position embeddings, as `train.py` prints them.

| Config | MLP | Parameters | Final val loss | `out_dir` |
|---|---|---|---|---|
| `train_original_gpt2.py` | GPT-2 (4x expansion) | 124M | 2.87 | `out-gpt2` |
| `train_cofrnet_gpt2.py` | CoFrGeNet-FNG, `mlp_expansion=1.0`, ReLU gate, `spectral` | 88M | 2.95 | `out-gpt2-cofrnet` |
| `train_cofrnet_isoparams.py` | CoFrGeNet-FNG, `mlp_expansion=2.0`, SiLU gate, `spectral`, `trunc_init=True` | 110M | 2.87 | `out-gpt2-cofrnet-isoparams` |

All CoFrNets use `cofrnet_width=5` and `cofrnet_depth=5`; attention is stock in all three. With
about 30% fewer parameters, CoFrGeNet-FNG (row 2) reaches a validation loss close to that of
GPT-2, and with about 14M fewer parameters (row 3) it matches it. With larger models, especially
MoEs, we have seen comparable performance with larger parameter savings than these.

```sh
# from the repository root
uv pip install -e ./core
cd examples/nanogpt
uv pip install -r requirements.txt

python data/openwebtext/prepare.py    # writes data/openwebtext/train.bin and val.bin

torchrun --standalone --nproc_per_node=8 train.py config/train_original_gpt2.py
torchrun --standalone --nproc_per_node=8 train.py config/train_cofrnet_gpt2.py
torchrun --standalone --nproc_per_node=8 train.py config/train_cofrnet_isoparams.py

python sample.py --out_dir=out-gpt2-cofrnet
```

`prepare.py` downloads OpenWebText (about 54GB, into the HuggingFace cache) and tokenizes it
with the GPT-2 encoding into `train.bin` (about 17GB) and `val.bin` (about 8.5MB).

On a single GPU, run `python train.py config/<config>.py` instead of `torchrun`, with a
smaller `--batch_size` or `--gradient_accumulation_steps` if needed (`train.py` divides
`gradient_accumulation_steps` by the number of GPUs, so on one GPU the default is 40 steps of
12 sequences).

To resume a run from its last checkpoint, pass the same config with `--init_from=resume` and
its `out_dir`, e.g.

```sh
torchrun --standalone --nproc_per_node=8 train.py config/train_cofrnet_gpt2.py \
    --init_from=resume --out_dir=out-gpt2-cofrnet
```

## Acknowledgments

The training code in this folder builds on the training backbone of
[Andrej Karpathy's nanoGPT](https://github.com/karpathy/nanoGPT) (commit `93a43d9`), which provides
the model skeleton, training loop, sampling, command-line configuration and data preparation.
`train.py`, `sample.py`, `configurator.py`, `data/shakespeare_char/prepare.py`,
`data/openwebtext/prepare.py` and `config/train_shakespeare_char.py` come from nanoGPT, with the
changes listed below. nanoGPT is MIT-licensed, copyright Andrej Karpathy; see [`LICENSE`](LICENSE).
It covers the nanoGPT-derived files in this folder.

### Changes relative to nanoGPT

- `model.py`: adds `CoFrNetMLP`, `CoFrNetAttention`, the `trunc_init` option and the `GPTConfig`
  fields in the Options table above. The MLP CoFrNet's `linear_direct` and `linear_output`
  weights, and the attention's `value` weights, get GPT-2's scaled residual init, like `c_proj`.
- `train.py`: adds the same fields as config options, stores them in the checkpoint's
  `model_args`, and refuses `init_from='gpt2*'` with `mlp='cofrnet'` or `attn='cofrnet'`.
- `sample.py`: imports `tiktoken` only when it is needed (GPT-2 encodings).
- `config/train_shakespeare_char_cofrnet.py`: the Shakespeare config with a CoFrNet MLP.
- `config/train_shakespeare_char_cofrnet_attn.py`: the Shakespeare config with CoFrNet attention.
- `config/train_original_gpt2.py`: nanoGPT's `config/train_gpt2.py` (GPT-2 124M on
  OpenWebText) with an `out_dir` and `wandb_log = False`, as the baseline for the two CoFrNet
  GPT-2 configs.
- `config/train_cofrnet_gpt2.py`: the GPT-2 config with a non-expanding CoFrNet MLP
  (`mlp_expansion=1.0`), as in the Non-Expanding Gated Continued Fraction Architecture paper.
- `config/train_cofrnet_isoparams.py`: the GPT-2 config with a CoFrNet MLP whose pre-mix is
  2x wide (`mlp_expansion=2.0`), a SiLU gate and truncated-normal init.
