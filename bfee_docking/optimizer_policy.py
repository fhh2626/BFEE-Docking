# SPDX-License-Identifier: GPL-3.0-or-later
"""Optimizer capability rules shared by the GUI and the portable worker."""

from dataclasses import dataclass


@dataclass(frozen=True)
class GlobalCapabilities:
    uses_local_optimizer: bool
    requires_gradients: bool = False
    allowed_local_optimizers: tuple[str, ...] | None = None
    default_local_optimizer: str = 'bfgs'

    def __post_init__(self):
        if type(self.uses_local_optimizer) is not bool or type(self.requires_gradients) is not bool:
            raise ValueError('Optimizer capability flags must be bools.')
        names = self.allowed_local_optimizers
        if names is not None:
            if not isinstance(names, (list, tuple)) or not all(isinstance(name, str) and name for name in names):
                raise ValueError('allowed_local_optimizers must be a list or tuple of optimizer names.')
            object.__setattr__(self, 'allowed_local_optimizers', tuple(names))
        if not isinstance(self.default_local_optimizer, str) or not self.default_local_optimizer:
            raise ValueError('default_local_optimizer must be an optimizer name.')

    def local_choices(self, has_gradients, installed):
        if self.requires_gradients and not has_gradients:
            return ()
        names = self.allowed_local_optimizers
        local = tuple(name for name in installed if names is None or name in names) if has_gradients else ()
        return local if self.uses_local_optimizer else (None, *local)

    def choose_local(self, current, choices):
        if current in choices:
            return current
        if self.default_local_optimizer in choices:
            return self.default_local_optimizer
        return choices[0]


# BFGS is a GUI policy for built-in Monte Carlo, not a new restriction on older jobs.
GUI_GLOBAL_CAPABILITIES = {
    'monte_carlo': GlobalCapabilities(True, allowed_local_optimizers=('bfgs',)),
    'pso': GlobalCapabilities(False),
}
DEFAULT_GLOBAL = 'monte_carlo'
FALLBACK_GLOBAL = 'pso'


def describe_global(optimizer):
    """Read PyDock's existing search contract and optional plugin declarations."""
    return GlobalCapabilities(
        optimizer.uses_local_optimizer,
        getattr(optimizer, 'requires_gradients', False),
        getattr(optimizer, 'allowed_local_optimizers', None),
        getattr(optimizer, 'default_local_optimizer', 'bfgs'),
    )


def build_global(name):
    # Only a disposable capability probe or the worker should import PyDock.
    from pydock.optimization.registry import global_optimizers

    optimizer = global_optimizers.build(name)
    return optimizer, describe_global(optimizer)
