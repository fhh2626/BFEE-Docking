# SPDX-License-Identifier: GPL-3.0-or-later
"""Optimizer capability rules shared by the GUI and the portable worker."""

from dataclasses import dataclass, fields, is_dataclass, replace
from inspect import signature


# Keep plugin/backend stdout out of the JSON response.
CAPABILITY_PROBE_SCRIPT = '''\
import json, os, sys
with os.fdopen(os.dup(1), 'w', encoding='ascii') as reply:
    with open(os.devnull, 'w') as discard:
        os.dup2(discard.fileno(), 1)
    try:
        %s
    except (Exception, SystemExit) as exc:
        answer = f'{type(exc).__name__}: {exc}'[:240]
    json.dump(answer, reply)
'''
BACKEND_REGISTRY_PROBE = CAPABILITY_PROBE_SCRIPT % '''\
from collections import Counter
        from importlib.metadata import entry_points
        from pydock import scoring
        from pydock.optimization.registry import global_optimizers, local_optimizers
        from pydock.scoring.registry import VINA_NAMES
        query_gradients = getattr(scoring, 'scoring_supports_gradients', None)
        providers = Counter(ep.name for ep in entry_points(group='pydock.scorers'))
        scorers = []
        for name in scoring.scoring_names():
            if providers[name] > 1 and name not in VINA_NAMES:
                # The old registry had no other built-ins and no capability query.
                if query_gradients is None:
                    continue
                # Built-ins win over overlapping entry points. Ambiguous plugin-only
                # names fail the query without loading a factory.
                try:
                    query_gradients(name)
                except ValueError:
                    continue
            scorers.append(name)
        answer = dict(global_optimizers=sorted(global_optimizers.factories),
                      local_optimizers=sorted(local_optimizers.factories), scorers=scorers)'''


@dataclass(frozen=True)
class GlobalCapabilities:
    uses_local_optimizer: bool
    requires_gradients: bool = False
    allowed_local_optimizers: tuple[str, ...] | None = None
    default_local_optimizer: str = 'bfgs'
    default_niches: int | None = None
    supported_search_parameters: tuple[str, ...] | None = None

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
        niches = self.default_niches
        if niches is not None and (type(niches) is not int or niches < 1):
            raise ValueError('Optimizer niches must be a positive integer.')
        parameters = self.supported_search_parameters
        if parameters is not None:
            if (not isinstance(parameters, (list, tuple))
                    or any(key not in ('exhaustiveness', 'search_steps', 'niches') for key in parameters)
                    or len(set(parameters)) != len(parameters)
                    or ('niches' in parameters) != (niches is not None)):
                raise ValueError('Invalid optimizer search parameter declaration.')
            object.__setattr__(self, 'supported_search_parameters', tuple(parameters))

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


# Fallback when PyDock is not installed. BFGS remains a GUI-only policy for Monte Carlo.
_BASE_SEARCH_PARAMETERS = ('exhaustiveness', 'search_steps')
GUI_GLOBAL_CAPABILITIES = {
    'monte_carlo': GlobalCapabilities(True, allowed_local_optimizers=('bfgs',),
                                      supported_search_parameters=_BASE_SEARCH_PARAMETERS),
    'pso': GlobalCapabilities(False, default_niches=16,
                              supported_search_parameters=(*_BASE_SEARCH_PARAMETERS, 'niches')),
}
DEFAULT_GLOBAL = 'pso'
FALLBACK_GLOBAL = 'pso'


def _legacy_default_niches(optimizer):
    if not is_dataclass(optimizer):
        return None
    init_fields = {field.name: None for field in fields(optimizer) if field.init}
    if 'niches' not in init_fields:
        return None
    try:
        # A **kwargs wrapper can accept the binding but still fix niches internally.
        constructor = signature(type(optimizer))
        if 'niches' not in constructor.parameters:
            return None
        constructor.bind(**init_fields)
    except (TypeError, ValueError):
        return None
    return optimizer.niches


def build_global(name, *, niches=None):
    # Only a disposable capability probe or the worker should import PyDock.
    from pydock import optimization
    from pydock.optimization.registry import global_optimizers

    optimizer = global_optimizers.build(name)
    describe = getattr(optimization, 'describe_global_optimizer', None)
    if describe is not None:
        search = describe(optimizer)
        default_niches = search.default_niches
        parameters = search.supported_search_parameters
        if niches is not None:
            optimizer = optimization.configure_global_optimizer(optimizer, niches=niches)
    else:
        # Preserve pre-capability backend behavior for existing jobs.
        default_niches = _legacy_default_niches(optimizer)
        parameters = _BASE_SEARCH_PARAMETERS
        if default_niches is not None:
            parameters = (*parameters, 'niches')
        if niches is not None:
            if default_niches is None:
                raise ValueError(f'Global optimizer {name!r} does not support Sub-swarms.')
            optimizer = replace(optimizer, niches=niches)
    return optimizer, GlobalCapabilities(
        optimizer.uses_local_optimizer,
        getattr(optimizer, 'requires_gradients', False),
        getattr(optimizer, 'allowed_local_optimizers', None),
        getattr(optimizer, 'default_local_optimizer', 'bfgs'),
        default_niches,
        parameters,
    )


def describe_gui_global(name):
    _, capabilities = build_global(name)
    if name == 'monte_carlo':
        capabilities = replace(capabilities, allowed_local_optimizers=('bfgs',))
    return capabilities
