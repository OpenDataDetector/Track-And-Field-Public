"""The pinned author matcher with defined behavior for empty native-solver inputs."""
import hashlib
import importlib.util
import json
import os
import sys
import sysconfig
from functools import cache
from importlib.metadata import version
from pathlib import Path

import torch
from hepattn.models.matcher import SOLVERS, Matcher


@cache
def double_precision_core():
    """Load the separately built double wrapper without shadowing author float LAP."""
    location = os.environ.get("PILOT_LAP64_ROOT")
    if not location:
        raise ImportError("Set PILOT_LAP64_ROOT to the directory holding the double-precision "
                          "lap1015 build (lap1015/_core*.so and build.json).")
    root = Path(location)
    path = root / "lap1015" / ("_core" + sysconfig.get_config_var("EXT_SUFFIX"))
    build = json.loads((root / "build.json").read_text())
    if hashlib.sha256(path.read_bytes()).hexdigest() != build["extension_sha256"]:
        raise ValueError("Double LAP extension does not match its recorded build.")
    name = "_pilot_lap64._core"
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load the recorded LAP extension: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def register_double_solver():
    core = double_precision_core()
    SOLVERS["lap1015_late64"] = lambda costs: core.linear_sum_assignment(costs, omp=False, eps=True)


def solver_provenance(solver):
    result = {"name": solver, "scipy_version": version("scipy")}
    if solver == "lap1015_late":
        import lap1015._core as core

        path = Path(core.__file__)
        result.update(extension_path=str(path), extension_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    elif solver == "lap1015_late64":
        path = Path(double_precision_core().__file__)
        result.update(extension_path=str(path), extension_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                      adaptation="author algorithm instantiated with double cost/solver arithmetic")
    return result


class EmptySafeMatcher(Matcher):
    def compute_matching(self, costs, object_valid_mask=None):
        if object_valid_mask is None or bool(object_valid_mask.any(dim=1).all()):
            return super().compute_matching(costs, object_valid_mask)
        indices = []
        for index in range(len(costs)):
            if bool(object_valid_mask[index].any()):
                indices.append(super().compute_matching(costs[index:index + 1],
                                                        object_valid_mask[index:index + 1]))
            else:
                # Every query is unmatched. Do not call native LAP with zero rows.
                indices.append(torch.arange(costs.shape[1]).unsqueeze(0))
        return torch.cat(indices)
