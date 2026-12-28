import sys,types
from cem_env import DEPS,CEMSolver
pkg='stable_worldmodel.envs.pusht'
sys.modules[pkg]=types.ModuleType(pkg)
sys.modules[pkg].__path__=[str(DEPS.joinpath(*pkg.split('.')))]
from stable_worldmodel.envs.pusht.env import PushT
