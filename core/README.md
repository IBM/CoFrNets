# CoFrNets: Continued Fraction Networks

This is the core `cofrnet` package: the PyTorch implementation of CoFrNets that the
[examples](https://github.com/ibm/cofrnets/tree/main/examples) build on. See the [repository README](https://github.com/ibm/cofrnets#readme) for an overview of
the project.

```python
import torch
from cofrnet import CoFrNet

net = CoFrNet(in_features=768, out_features=768, width=5, depth=5)
x = torch.randn(32, 768)
y = net(x)                        # x: (..., 768) -> y: (..., 768)
```

A CoFrNet computes `y = linear_direct(x) + linear_output(continued fractions of x)`, where the
partial denominators of each continued fraction are affine functions of `x`. A non-linearity can
also be applied on top of the affine functions, referred to as reparameterization (`a_reparam`).
For example, the default setting above (the same as the `'spectral'` preset below, which uses the
`GershgorinSPD` reparameterization) makes the partial denominators positive and bounded from below
by a Gershgorin radius plus a small margin, which then avoids poles in the continued fraction.
Other options select how the division by the denominator continuant `K[0]` is protected
(`division`) and how gradients are computed (`backward`). See the `CoFrNet` docstring for all
options.

Below are two presets that initialize these options to combinations that we have used in our work
(not all combinations are valid):

```python
CoFrNet.from_preset('spectral', 768, 768, width=5, depth=5)  # Spec-CoFrGeNet (Pal et al., 2026)
CoFrNet.from_preset('logexp', 768, 768, width=5, depth=5)    # Non-Expanding Gated Continued Fraction Architecture (Dhurandhar et al., NeurIPS 2026)
```

For more details on the options and these presets, see the `CoFrNet` docstring and
the papers in the [repository README](https://github.com/ibm/cofrnets#citation).

## Installation and testing

From the repository root, using [uv](https://docs.astral.sh/uv/):

```sh
uv venv --python 3.12
source .venv/bin/activate        # on Windows: .venv\Scripts\activate
uv pip install -e ./core         # the package
uv pip install -e "./core[test]" # the package and the test dependencies
pytest core/tests
```

The package requires Python 3.10 or newer and PyTorch 2.0 or newer. A passing run reports some
skipped tests: the Gershgorin reparametrizations do not support learned partial numerators, so those
gradient tests are skipped by design.
