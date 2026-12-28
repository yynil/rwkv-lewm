"""Build a private copy of the second-stage class definitions, without changing the trainer."""

import importlib.util

import dynamics
import stateful


def fused_dynamics():
    spec = importlib.util.spec_from_file_location("_x070_opt_in", dynamics.__file__)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.scan = stateful.scan
    return module.Dynamics(True)
