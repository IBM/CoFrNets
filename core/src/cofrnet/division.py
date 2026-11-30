# Copyright IBM Corp. 2026
# SPDX-License-Identifier: Apache-2.0
"""Protections of the division K[1] / K[0] against K[0] near zero.

Each option is a frozen dataclass carrying its own parameters, so `epsilon` exists only when a
division option is in use. Options can be given as an object (`Cap(epsilon=0.05)`), a registered
name (`'cap'`, meaning the defaults), or a dict (`{'name': 'cap', 'epsilon': 0.05}`).

Division is split into two steps so that one denominator can serve many numerators: `prepare`
computes everything that depends on the denominator alone, and `apply` combines it with a
numerator without dividing. The custom backward relies on this to divide by K[0] only once for
the forward and backward together.
"""

import dataclasses
from dataclasses import dataclass
from typing import ClassVar

import torch

_REGISTRY = {}


class Division:
    """Base class for division options.

    Subclasses are frozen dataclasses with an `epsilon` field, registered with
    `register_division`, and implement `prepare` and `apply`.
    """

    name: ClassVar[str]
    epsilon: float

    def __post_init__(self):
        if not self.epsilon > 0:
            raise ValueError(f"epsilon must be > 0, got {self.epsilon}")

    def prepare(self, den):
        """Returns a tuple of tensors, shaped like `den`, that depends on the denominator only."""
        raise NotImplementedError

    def apply(self, num, prepared):
        """Returns num / den from the output of `prepare(den)`; broadcasts like num * den."""
        raise NotImplementedError

    def ratio(self, num, den):
        """Returns num / den with den protected; broadcasts like num / den."""
        return self.apply(num, self.prepare(den))

    def to_dict(self):
        """Returns this option as plain data, e.g. {'name': 'cap', 'epsilon': 0.1}."""
        return {'name': self.name, **dataclasses.asdict(self)}


def register_division(name):
    """Returns a class decorator that registers a `Division` subclass under `name`."""
    def register(cls):
        if name in _REGISTRY:
            raise ValueError(f"division {name!r} is already registered")
        cls.name = name
        _REGISTRY[name] = cls
        return cls
    return register


@register_division('cap')
@dataclass(frozen=True)
class Cap(Division):
    """K1 * sign(K0) / max(|K0|, epsilon), with sign(0) = +1.

    Caps the magnitude of the reciprocal 1/K0 at 1/epsilon. `prepare` returns the capped
    division, so `apply` is a multiplication.
    """

    epsilon: float = 0.1

    def prepare(self, den):
        sign = torch.where(den >= 0, torch.ones_like(den), -torch.ones_like(den))
        return (torch.reciprocal(torch.where(den.abs() < self.epsilon, sign * self.epsilon, den)),)

    def apply(self, num, prepared):
        return num * prepared[0]


@register_division('logexp')
@dataclass(frozen=True)
class LogExp(Division):
    """The value of `Cap`, computed as sign(K1) sign(K0) exp(log|K1| - log max(|K0|, epsilon)).

    Kept alongside `Cap` because it was found to be more stable and faster in large training
    runs, for reasons not yet understood. `prepare` returns log max(|K0|, epsilon) and sign(K0).
    Each `apply` still takes a log and an exp, so the custom backward needs about `depth` of
    each, whereas `Cap` needs only multiplications there.

    Known issues, kept for now to reproduce existing results:
        - At exactly K0 = 0, torch.sign(K0) = 0 makes the value 0, whereas `Cap` returns
          K1/epsilon. This is probably unintended: K0 = 0 should be treated like
          0 < |K0| < epsilon. The custom backward inherits it, since every ratio K[k]/K[0] is 0
          there, so the gradient is 0 too.
        - With backward='autograd', the gradient at exactly K1 = 0 is 0 rather than the true
          sign(K0)/max(|K0|, epsilon) (see the comment in `apply`). The custom backward does not
          differentiate through `apply` and is unaffected.
        - Applying the log-exp to the denominator only, K1 * sign(K0) * exp(-log max(|K0|, eps))
          with sign(0) = +1, would fix both, but changes the computation the stability
          observation was made with.
    """

    epsilon: float = 0.1

    def prepare(self, den):
        return torch.log(den.abs().clamp(min=self.epsilon)), torch.sign(den)

    def apply(self, num, prepared):
        log_den, sign_den = prepared
        signs = torch.sign(num) * sign_den
        if not num.requires_grad:
            return signs * torch.exp(torch.log(num.abs()) - log_den)
        # Under autograd, log|num| at num = 0 has an infinite derivative. Gating only the output
        # with torch.where is not enough: autograd still runs the backward of the unselected
        # branch, multiplying its zero gradient by 1/|num| = inf, and 0 * inf = NaN. So the log
        # must also see a safe value there ("double where"). This makes the gradient at num = 0
        # zero rather than the true value.
        nonzero = num != 0
        safe_abs = torch.where(nonzero, num.abs(), torch.ones_like(num))
        return torch.where(nonzero, signs * torch.exp(torch.log(safe_abs) - log_den),
                           torch.zeros_like(num))


def prepare(den, division):
    """Prepares the denominator `den` for `apply`; exact reciprocal if `division` is None."""
    return (torch.reciprocal(den),) if division is None else division.prepare(den)


def apply(num, prepared, division):
    """Returns num / den from `prepare(den, division)`; broadcasts like num * den."""
    return num * prepared[0] if division is None else division.apply(num, prepared)


def divide(num, den, division):
    """Returns num / den, protected by `division` (a `Division`, or None for exact division)."""
    return apply(num, prepare(den, division), division)


def parse_division(value):
    """Converts an option object, registered name, dict or None to a `Division` or None.

    Raises:
        TypeError: If `value` has none of these forms.
        ValueError: If the name is not registered or a dict has no 'name' key.
    """
    return _parse(value, Division, _REGISTRY, 'division')


def _parse(value, base, registry, kind):
    if value is None or isinstance(value, base):
        return value
    if isinstance(value, str):
        name, kwargs = value, {}
    elif isinstance(value, dict):
        kwargs = dict(value)
        if 'name' not in kwargs:
            raise ValueError(f"a {kind} dict needs a 'name' key, got {value!r}")
        name = kwargs.pop('name')
    else:
        raise TypeError(f"{kind} must be an option object, a name, a dict or None, got {value!r}")
    if name not in registry:
        raise ValueError(f"unknown {kind} {name!r}; registered: {sorted(registry)}")
    return registry[name](**kwargs)
