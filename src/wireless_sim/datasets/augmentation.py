"""Data augmentation for SpatialSample RSSI heatmaps.

Applies geometric transforms and additive noise to inflate a small Dataset_floor1
collection (6 samples) into a larger training set (~96+ samples).

Public API
----------
    from wireless_sim.datasets.augmentation import augment_samples

    augmented = augment_samples(base_samples, noise_copies=2)
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Sequence

import numpy as np

from wireless_sim.datasets.spatial import SpatialSample


# ---------------------------------------------------------------------------
# Normalisation helpers (lives here so pickle can always resolve the class)
# ---------------------------------------------------------------------------

@dataclass
class RSSINormStats:
    """Min/max used to normalise RSSI grids from dBm → [0, 1]."""

    rssi_min: float
    rssi_max: float

    def normalise(self, grid: np.ndarray) -> np.ndarray:
        """Map raw dBm values to [0, 1] float32."""
        span = self.rssi_max - self.rssi_min
        if span == 0:
            return np.zeros_like(grid, dtype=np.float32)
        return ((grid - self.rssi_min) / span).astype(np.float32)

    def denormalise(self, grid: np.ndarray) -> np.ndarray:
        """Map [0, 1] predictions back to dBm float32."""
        span = self.rssi_max - self.rssi_min
        return (grid * span + self.rssi_min).astype(np.float32)


# ---------------------------------------------------------------------------
# Low-level array transforms
# ---------------------------------------------------------------------------

def _flip_h(arr: np.ndarray) -> np.ndarray:
    """Horizontal flip (mirror left↔right) for a (..., H, W) array."""
    return np.flip(arr, axis=-1).copy()


def _flip_v(arr: np.ndarray) -> np.ndarray:
    """Vertical flip (mirror top↔bottom) for a (..., H, W) array."""
    return np.flip(arr, axis=-2).copy()


def _rot90(arr: np.ndarray, k: int = 1) -> np.ndarray:
    """Rotate 90° counter-clockwise k times for a (..., H, W) array."""
    return np.rot90(arr, k=k, axes=(-2, -1)).copy()


def _add_noise(arr: np.ndarray, sigma: float = 1.0, rng: np.random.Generator | None = None) -> np.ndarray:
    """Add Gaussian noise N(0, sigma) to arr."""
    if rng is None:
        rng = np.random.default_rng()
    return (arr + rng.normal(0.0, sigma, size=arr.shape)).astype(arr.dtype)


# ---------------------------------------------------------------------------
# Per-sample transform
# ---------------------------------------------------------------------------

def _transform_sample(
    sample: SpatialSample,
    *,
    transform_fn_input,
    transform_fn_target,
    suffix: str,
) -> SpatialSample:
    """Apply separate transform functions to input channels and target/mask."""
    new_input = transform_fn_input(sample.input_channels)
    new_target = transform_fn_target(sample.target_grid)
    new_mask = transform_fn_target(sample.target_mask)
    return SpatialSample(
        environment=sample.environment,
        tx_id=f"{sample.tx_id}_{suffix}",
        input_channels=new_input.astype(np.float32),
        target_grid=new_target.astype(np.float32),
        target_mask=new_mask.astype(np.float32),
        floorplan=sample.floorplan,
    )


# ---------------------------------------------------------------------------
# Geometric augmentation
# ---------------------------------------------------------------------------

def geometric_augment(sample: SpatialSample) -> list[SpatialSample]:
    """Return 7 geometric variants of *sample* (excluding the original).

    Variants:
      flip_h, flip_v, flip_hv,
      rot90, rot180, rot270,
      flip_h + rot90

    All transforms are applied identically to ``input_channels``,
    ``target_grid``, and ``target_mask`` so spatial correspondence is preserved.
    """
    variants: list[SpatialSample] = []

    def _make(fn_2d, suffix):
        def input_fn(x):   return fn_2d(x)
        def target_fn(x):  return fn_2d(x)
        return _transform_sample(sample, transform_fn_input=input_fn,
                                 transform_fn_target=target_fn, suffix=suffix)

    variants.append(_make(_flip_h,                          "fh"))
    variants.append(_make(_flip_v,                          "fv"))
    variants.append(_make(lambda a: _flip_v(_flip_h(a)),    "fhv"))
    variants.append(_make(lambda a: _rot90(a, 1),           "r90"))
    variants.append(_make(lambda a: _rot90(a, 2),           "r180"))
    variants.append(_make(lambda a: _rot90(a, 3),           "r270"))
    variants.append(_make(lambda a: _rot90(_flip_h(a), 1),  "fhr90"))
    return variants


# ---------------------------------------------------------------------------
# Noise augmentation
# ---------------------------------------------------------------------------

def noise_augment(
    sample: SpatialSample,
    *,
    n_copies: int = 2,
    sigma: float = 1.0,
    seed: int | None = None,
) -> list[SpatialSample]:
    """Return ``n_copies`` noise-perturbed copies of *sample*.

    Noise is added **only to target_grid** (RSSI values), not to the binary
    input channels (wall mask / AP impulses), which have no meaningful SNR.
    ``sigma`` is in dBm.
    """
    rng = np.random.default_rng(seed)
    copies: list[SpatialSample] = []
    for i in range(n_copies):
        noisy_target = _add_noise(sample.target_grid, sigma=sigma, rng=rng)
        copies.append(
            SpatialSample(
                environment=sample.environment,
                tx_id=f"{sample.tx_id}_n{i}",
                input_channels=sample.input_channels.copy(),
                target_grid=noisy_target,
                target_mask=sample.target_mask.copy(),
                floorplan=sample.floorplan,
            )
        )
    return copies


# ---------------------------------------------------------------------------
# Combined augmentation pipeline
# ---------------------------------------------------------------------------

def augment_samples(
    samples: Sequence[SpatialSample],
    *,
    noise_copies: int = 2,
    noise_sigma: float = 1.0,
    include_originals: bool = True,
    seed: int | None = 42,
) -> list[SpatialSample]:
    """Inflate *samples* using geometric transforms and noise injection.

    Pipeline for each base sample:
      1. Collect original (if ``include_originals=True``)
      2. Generate 7 geometric variants
      3. For each of the 8 (original + geometric) samples, add ``noise_copies``
         noise-perturbed copies

    Example counts with defaults (6 base samples):
      - 6 originals
      - 6 × 7  = 42 geometric variants
      - (6 + 42) × 2 = 96 noise copies
      ─────────────────────────────────
      Total = 6 + 42 + 96 = **144 samples**

    Parameters
    ----------
    samples        : base SpatialSample list (e.g. 6 from ingestor)
    noise_copies   : how many noise-perturbed copies per geometric variant
    noise_sigma    : std-dev of additive Gaussian noise in dBm
    include_originals : whether to include unmodified base samples
    seed           : RNG seed for reproducibility

    Returns
    -------
    list[SpatialSample] : augmented collection, shuffled for variety
    """
    rng = np.random.default_rng(seed)
    result: list[SpatialSample] = []

    for sample in samples:
        # 1. collect base + geometric variants
        geo_pool: list[SpatialSample] = []
        if include_originals:
            geo_pool.append(sample)
        geo_pool.extend(geometric_augment(sample))

        # 2. for each geometric variant, add noise copies
        result.extend(geo_pool)
        for s in geo_pool:
            result.extend(
                noise_augment(s, n_copies=noise_copies, sigma=noise_sigma, seed=int(rng.integers(10_000)))
            )

    # shuffle so batches contain diverse environments
    indices = rng.permutation(len(result))
    return [result[i] for i in indices]


# ---------------------------------------------------------------------------
# Quick stats helper
# ---------------------------------------------------------------------------

def augmentation_summary(original_count: int, noise_copies: int = 2) -> str:
    """Return a human-readable summary of expected augmentation counts."""
    geo_variants = 7
    originals = original_count
    geo_total = original_count * geo_variants
    noise_total = (originals + geo_total) * noise_copies
    total = originals + geo_total + noise_total
    return (
        f"  Base samples         : {original_count}\n"
        f"  Geometric variants   : {geo_total}  ({geo_variants} per sample)\n"
        f"  Noise copies         : {noise_total}  ({noise_copies} per geo variant)\n"
        f"  ─────────────────────────────────────\n"
        f"  Total after augment  : {total}"
    )
