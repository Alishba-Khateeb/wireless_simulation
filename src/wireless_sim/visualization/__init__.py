"""Visualization helpers with plotting dependencies kept lazy."""

__all__ = ["HeatmapPrediction", "plot_heatmap", "plot_wall_mask", "predict_floor1_heatmap"]


def __getattr__(name: str) -> object:
    if name in {"plot_heatmap", "plot_wall_mask"}:
        from wireless_sim.visualization import plots

        return getattr(plots, name)
    if name in {"HeatmapPrediction", "predict_floor1_heatmap"}:
        from wireless_sim.visualization import heatmap

        return getattr(heatmap, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
