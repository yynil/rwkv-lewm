"""Load just the upstream TwoRoom environment and solver, without SWM's training extras."""

from pathlib import Path
import sys
import types

DEPS = Path(__file__).resolve().parent / ".cemdeps"
if not (DEPS / "stable_worldmodel").is_dir():
    from importlib.util import find_spec
    DEPS = Path(find_spec("stable_worldmodel").origin).parent.parent
sys.path.insert(0, str(DEPS))
for suffix in ("", ".envs", ".envs.two_room", ".solver"):
    name = "stable_worldmodel" + suffix
    package = types.ModuleType(name)
    package.__path__ = [str(DEPS.joinpath(*name.split(".")))]
    sys.modules[name] = package
from stable_worldmodel.envs.two_room.env import TwoRoomEnv as TwoRoomEnv  # noqa: E402
from stable_worldmodel.solver.cem import CEMSolver as CEMSolver  # noqa: E402


def reset(env, start, goal, seed):
    env.reset(seed=int(seed), options=dict(variation=[], state=start, target_state=goal))
