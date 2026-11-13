"""ReMoE and router-only Joint Router Adaptation baselines: same trainer, different loss."""

from .train_router import Config


def remoe_config(**kw):
    return Config(method="remoe", deployed_policy="lru", **kw)


def jra_config(**kw):
    return Config(method="jra", deployed_policy="lru", **kw)
