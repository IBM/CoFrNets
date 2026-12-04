![CoFrNets logo](docs/assets/logos/darkmode_cofrnet_wide.svg#gh-dark-mode-only)
![CoFrNets logo](docs/assets/logos/lightmode_cofrnet_wide.svg#gh-light-mode-only)

[![License: Apache 2.0](https://img.shields.io/badge/License-Apache%202.0-yellow.svg)](https://www.apache.org/licenses/LICENSE-2.0)  [![](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/) [![Issues](https://img.shields.io/badge/Issues-Report%20a%20Problem-blue)](https://github.com/ibm/cofrnets/issues)  [![Discussions](https://img.shields.io/badge/Discussions-Ask%20and%20Discuss-blue)](https://github.com/IBM/CoFrNets/discussions)

**Try it in your browser:** an interactive notebook on univariate functions. [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/IBM/CoFrNets/blob/main/examples/univariate/univariate_variants.ipynb)

## Overview
CoFrNets (Continued Fraction Networks) are neural network layers built from continued fractions. In this repository we implement CoFrNets in PyTorch, as a drop-in replacement for a feed-forward layer, with at most one division per (CoFrNet) ladder (see [How it works](#how-it-works)), rather than one division per level of the ladder. The provided versions also work for generative modeling by replacing critical components such as FFNs (or even attention) with CoFrNets in leading generative architectures such as Transformers or MoEs. The resulting models are parameter-efficient and competitive.

```python
import torch
from cofrnet import CoFrNet

net = CoFrNet(in_features=768, out_features=768, width=5, depth=5)
x = torch.randn(32, 768)
y = net(x)                        # x: (..., 768) -> y: (..., 768)
```

The repository has two parts:
- [`core/`](core/): the `cofrnet` package, a PyTorch `nn.Module` (`CoFrNet`) that can be used as a drop-in replacement for a feed-forward layer.
- [`examples/`](examples/): an interactive notebook on univariate functions, tabular classifiers, and language modeling with CoFrGeNets, where the MLP and/or attention of a Transformer is replaced by CoFrNets.

See [`core/README.md`](core/README.md) for the options and presets.

### How it works
Given $d$ real numbers $a := (a_1,\ldots,a_d)$ (known as *partial denominators*) plus $a_0$, a continued fraction (one "ladder" in a CoFrNet) can be written as:

$a_0+\cfrac{1}{a_1+\cfrac{1}{\ddots+\cfrac{1}{a_{d-1}+\cfrac{1}{a_d}}}}$

A CoFrNet instantiates each $a_i=f(w_ix)$, where $x$ is the input and $w_i$ is a learned parameter vector (bias term is absorbed in $x$). $f(.)$ may be the identity function but can take other forms (as in our spectral parametrization). The above continued fraction, which requires $d$ divisions naively, can be equivalently written in terms of polynomials known as *continuants*, requiring only multiplications and additions, followed by one division that takes a ratio of continuants. Our implementation uses this equivalence and thus performs at most one division per ladder.

## Install from repo

### Prerequisites

The package requires Python 3.10 or newer and PyTorch 2.0 or newer (installed automatically). We use [uv](https://docs.astral.sh/uv/) as the package manager. Install `uv` with either:

```sh
curl -LsSf https://astral.sh/uv/install.sh | sh
```

or using [Homebrew](https://brew.sh):

```sh
brew install uv
```

or using pip (use this on Windows):

```sh
pip install uv
```

### Installation

Clone the repository and install the `cofrnet` package into a virtual environment:

```sh
git clone https://github.com/ibm/cofrnets.git
cd cofrnets
uv venv --python 3.12
source .venv/bin/activate        # on Windows: .venv\Scripts\activate
uv pip install -e ./core
```

Python 3.12 is recommended, but 3.11 and 3.10 are also supported: use `--python 3.11` or `--python 3.10` in place of `--python 3.12`.

## Tests

Install the test dependencies and run the tests from the repository root:

```sh
uv pip install -e "./core[test]"
pytest core/tests
```

Some gradient tests are skipped by design (the Gershgorin reparametrizations do not support learned partial numerators), so a passing run reports a number of skipped tests. These tests, plus a secrets scan and license-header check, run in CI on every pull request.

## Examples

With the package installed as above, we suggest going through the examples in this order:

1. **Univariate functions** ([`examples/univariate`](examples/univariate/)) is an interactive notebook for visualizing how CoFrNets behave. It fits three one-dimensional functions with three CoFrNet variants, with widgets for the options, in under a minute on a CPU. You can run it in your browser in Google Colab, without installing anything: [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/IBM/CoFrNets/blob/main/examples/univariate/univariate_variants.ipynb). To run it locally:

   ```sh
   uv pip install -r examples/univariate/requirements.txt
   cd examples/univariate
   jupyter lab univariate_variants.ipynb
   ```

2. **Tabular classification** ([`examples/tabular`](examples/tabular/)) is another quick way to get comfortable with CoFrNets. It trains a CoFrNet classifier on a UCI dataset in a minute or so on a CPU:

   ```sh
   uv pip install -r examples/tabular/requirements.txt
   cd examples/tabular
   python train.py --dataset=magic
   ```

3. **Language modeling** ([`examples/nanogpt`](examples/nanogpt/)) replaces the MLP and/or attention of a Transformer with CoFrNets (resulting in a CoFrGeNet), using the nanoGPT training code at two scales: a small character-level model on Shakespeare data (runs on a CPU), and GPT-2 (124M) on OpenWebText (needs GPUs):

   ```sh
   uv pip install -r examples/nanogpt/requirements.txt
   cd examples/nanogpt
   python data/shakespeare_char/prepare.py
   python train.py config/train_shakespeare_char_cofrnet.py --device=cpu --compile=False
   python sample.py --out_dir=out-shakespeare-char-cofrnet --device=cpu
   ```

4. **Your own models.** Once you are comfortable with the examples, `CoFrNet` can replace the feed-forward layers in your own models, as in the snippet in the [Overview](#overview). The language modeling example shows how. You can also create hybrid models where only a subset of the MLP or attention layers are replaced.

Each example folder has its own README with all options and results.

## Relevant papers

The ideas in this repository are described in the following papers:

- **CoFrGeNet: Continued Fraction Architectures for Language Generation.** ICML 2026.
  [OpenReview](https://openreview.net/forum?id=wjc6oz63WL)
- **Non-Expanding Gated Continued Fraction Architecture for Feedforward Layers in Language Models.**
  NeurIPS 2026. [OpenReview](https://openreview.net/forum?id=csNiporPZm)
- **Spec-CoFrGeNet: Reparametrizing Continued Fraction Networks for Stable and Accurate Training.**
  arXiv preprint. [arXiv:2611.32041](https://arxiv.org/abs/2611.32041)

BibTeX entries are in [Citation](#citation).

## Related work

An earlier CoFrNet implementation is available in [AIX360](https://github.com/Trusted-AI/AIX360). It evaluates each ladder using one division per level, whereas this repository uses continuants, which need at most one division per ladder, improving speed and stability. Moreover, the new implementation is effective for generative modeling; one example is language models, shown in [`examples/nanogpt`](examples/nanogpt/), and we have also applied it to image generation using diffusion models.

## Citation
If you use or appreciate this repository, please star it and cite the following works:

```bibtex
@inproceedings{dhurandhar2026cofrgenet,
  author    = {Amit Dhurandhar and
               Vijil Chenthamarakshan and
               Dennis Wei and
               Tejaswini Pedapati and
               Karthikeyan Natesan Ramamurthy and
               Rahul Nair},
  title     = {CoFrGeNet: Continued Fraction Architectures for Language Generation},
  booktitle = {Proceedings of the 43rd International Conference on Machine Learning},
  year      = {2026},
  url       = {https://openreview.net/forum?id=wjc6oz63WL}
}

@inproceedings{dhurandhar2026nonexpanding,
  author    = {Amit Dhurandhar and
               Vijil Chenthamarakshan and
               Karthikeyan Natesan Ramamurthy and
               Dennis Wei and
               Rahul Nair},
  title     = {Non-Expanding Gated Continued Fraction Architecture for Feedforward Layers in Language Models},
  booktitle = {Advances in Neural Information Processing Systems},
  year      = {2026},
  url       = {https://openreview.net/forum?id=csNiporPZm}
}

@misc{pal2026speccofrnet,
  author    = {Soumyadeep Pal and
               Amit Dhurandhar and
               Vijil Chenthamarakshan and
               Dennis Wei and
               Karthikeyan Natesan Ramamurthy},
  title     = {Spec-CoFrGeNet: Reparametrizing Continued Fraction Networks for Stable and Accurate Training},
  note      = {arXiv:2611.32041},
  year      = {2026},
  url       = {https://arxiv.org/abs/2611.32041}
}
```

## License
The code in this repository is released under the [Apache License 2.0](LICENSE), except
[`examples/nanogpt/`](examples/nanogpt/), which is adapted from
[nanoGPT](https://github.com/karpathy/nanoGPT) and remains under its
[MIT License](examples/nanogpt/LICENSE) (Copyright (c) 2022 Andrej Karpathy).
Each Apache-licensed Python file carries an `SPDX-License-Identifier: Apache-2.0` header.

## Contributing

Contributions are welcome. All commits must be signed off (`git commit -s`), which certifies that you agree to the [Developer Certificate of Origin](https://developercertificate.org). See [`CONTRIBUTING.md`](CONTRIBUTING.md) for how to report issues, set up a development environment, run the tests and pre-commit checks, and submit a pull request. Everyone taking part is expected to follow the [Code of Conduct](CODE_OF_CONDUCT.md). Please do not report security vulnerabilities through public GitHub issues. Instead, follow the instructions in [`SECURITY.md`](SECURITY.md). If you have any questions, just ask! [GitHub Discussions](https://github.com/IBM/CoFrNets/discussions) is the place for any questions, comments and ideas for potential contributions that you would like to discuss with the community.

## Get involved

Let's form a community around CoFrNets! Ask a question, report a bug or express interest in contributing by [opening an issue](https://github.com/ibm/cofrnets/issues).

## IBM ❤️ Open Source AI

CoFrNets has been brought to you by IBM in the hope of building a larger community around continued fraction architectures.
