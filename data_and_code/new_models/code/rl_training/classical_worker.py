"""Load the frozen SB3 pipe loop without importing algorithm packages in a child."""

import ast
import hashlib
from pathlib import Path
import sysconfig

import cloudpickle


PINNED_WORKER_MODULE = '828006dc66a283493d67bc3416e984e2492e62268bd28d25786a1dd60393fb51'


class FactoryTransport:
    def __init__(self, var):
        self.var = var

    def __getstate__(self):
        return cloudpickle.dumps(self.var)

    def __setstate__(self, payload):
        self.var = cloudpickle.loads(payload)


def worker_entry(remote, parent_remote, factory):
    import gymnasium as gym

    def patch_env(env):
        if not isinstance(env, gym.Env):
            raise TypeError('The lightweight B worker requires the frozen Gymnasium environment')
        return env

    def is_wrapped(env, wrapper_class):
        while isinstance(env, gym.Wrapper):
            if isinstance(env, wrapper_class):
                return True
            env = env.env
        return False

    source = Path(sysconfig.get_path('purelib')) / 'stable_baselines3/common/vec_env/subproc_vec_env.py'
    raw = source.read_bytes()
    if hashlib.sha256(raw).hexdigest() != PINNED_WORKER_MODULE:
        raise RuntimeError('The installed SB3 worker differs from the verified version')
    function = next(node for node in ast.parse(raw).body if isinstance(node, ast.FunctionDef) and node.name == '_worker')
    # Keep the installed worker body and inject its two Gymnasium helpers. The
    # package import at the top of the worker would load every SB3 algorithm.
    function.body = function.body[1:]
    for arg in function.args.args:
        arg.annotation = None
    namespace = {'_patch_env': patch_env, 'is_wrapped': is_wrapped}
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(source), 'exec'), namespace)
    namespace['_worker'](remote, parent_remote, factory)


def classical_subproc(factories):
    from unittest.mock import patch

    from stable_baselines3.common.vec_env import subproc_vec_env

    with patch.object(subproc_vec_env, '_worker', worker_entry), \
            patch.object(subproc_vec_env, 'CloudpickleWrapper', FactoryTransport):
        return subproc_vec_env.SubprocVecEnv(factories)
