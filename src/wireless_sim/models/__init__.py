"""Model definitions with optional deep-learning imports kept lazy."""

from wireless_sim.models.baseline import create_baseline_regressor

__all__ = [
    "MLPRegressor",
    "PhysicsAwareCoordinateNetwork",
    "UNetRegressor",
    "create_baseline_regressor",
]


def __getattr__(name: str) -> object:
    if name == "UNetRegressor":
        from wireless_sim.models.unet import UNetRegressor

        return UNetRegressor
    if name == "MLPRegressor":
        from wireless_sim.models.mlp import MLPRegressor

        return MLPRegressor
    if name == "PhysicsAwareCoordinateNetwork":
        from wireless_sim.models.coordinate_network import PhysicsAwareCoordinateNetwork

        return PhysicsAwareCoordinateNetwork
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
