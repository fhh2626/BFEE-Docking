# SPDX-License-Identifier: GPL-3.0-or-later
"""Optimizer capability rules shared by the GUI and the portable worker."""

from dataclasses import dataclass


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
    requires_local_optimizer: bool
    default_niches: int | None = None
    supported_search_parameters: tuple[str, ...] | None = None

    def __post_init__(self):
        if type(self.requires_local_optimizer) is not bool:
            raise ValueError('requires_local_optimizer must be a bool.')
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

    def local_choices(self, scorer_has_gradients, installed):
        usable = tuple(name for name in installed
                       if installed.get(name) != LOCAL_OPTIMIZER_UNAVAILABLE
                       and (scorer_has_gradients or installed.get(name) is False))
        if self.requires_local_optimizer:
            return usable
        return (None, *usable)

    def choose_local(self, current, choices):
        if current in choices:
            return current
        if 'bfgs' in choices:
            return 'bfgs'
        return choices[0]


# A lazy capability probe can prove that a discovered optimizer is gradient-free, but a
# broken plugin must not make every other optimizer unavailable. GUI-only tri-state marker.
LOCAL_OPTIMIZER_UNAVAILABLE = 'unavailable'

# Fallback when PyDock is not installed. BFGS remains a GUI-only policy for Monte Carlo.
_BASE_SEARCH_PARAMETERS = ('exhaustiveness', 'search_steps')
GUI_GLOBAL_CAPABILITIES = {
    'monte_carlo': GlobalCapabilities(True, supported_search_parameters=_BASE_SEARCH_PARAMETERS),
    'pso': GlobalCapabilities(False, default_niches=16,
                              supported_search_parameters=(*_BASE_SEARCH_PARAMETERS, 'niches')),
}
DEFAULT_GLOBAL = 'pso'
FALLBACK_GLOBAL = 'pso'


def local_requires_gradients(name):
    """Read the selected local optimizer's class declaration without optimizing."""
    from pydock.optimization.registry import local_optimizers

    return bool(type(local_optimizers.build(name)).requires_gradients)


def describe_gui_global(name):
    """Inspect one global optimizer in a disposable backend probe without running a search."""
    from pydock.optimization.registry import describe_global_optimizer

    search = describe_global_optimizer(name)
    if type(search.supported_search_parameters) is not tuple:
        # Undeclared parameters mean that the GUI cannot prove an override is effective.
        parameters = ()
    else:
        parameters = search.supported_search_parameters
    return GlobalCapabilities(search.requires_local_optimizer, search.default_niches, parameters)
