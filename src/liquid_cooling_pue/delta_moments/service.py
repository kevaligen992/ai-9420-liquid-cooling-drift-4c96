"""Numerically stable streaming mean, variance, and covariance estimators."""

from __future__ import annotations

import math
from typing import Iterable, Mapping

from .contracts import (
    DEFAULT_COVARIANCE_PAIRS,
    CovarianceSnapshot,
    MomentsError,
    MomentsErrorCode,
    ScalarMomentSnapshot,
    VectorMomentSnapshot,
)


def _check_finite(value: float, label: str) -> float:
    fval = float(value)
    if not math.isfinite(fval):
        raise MomentsError(
            MomentsErrorCode.ERR_NON_FINITE,
            f"non-finite observation in {label}: {value!r}",
        )
    return fval


class ShiftedScalarAccumulator:
    """Single-pass anchor-shifted accumulator with Chan parallel merge support."""

    def __init__(self, zero_var_eps: float = 1e-12) -> None:
        if zero_var_eps < 0.0 or not math.isfinite(zero_var_eps):
            raise MomentsError(
                MomentsErrorCode.ERR_INVALID_EPSILON,
                f"invalid zero_var_eps: {zero_var_eps!r}",
            )
        self._zero_var_eps = zero_var_eps
        self._count: int = 0
        self._anchor: float = 0.0
        self._mean_shifted: float = 0.0
        self._m2: float = 0.0
        self._min_val: float = math.inf
        self._max_val: float = -math.inf

    @property
    def count(self) -> int:
        return self._count

    def update(self, value: float) -> None:
        """Incorporate a single finite observation in O(1) time and memory."""
        x = _check_finite(value, "scalar")
        if self._count == 0:
            self._count = 1
            self._anchor = x
            self._mean_shifted = 0.0
            self._m2 = 0.0
            self._min_val = x
            self._max_val = x
            return
        self._count += 1
        shifted = x - self._anchor
        delta = shifted - self._mean_shifted
        self._mean_shifted += delta / self._count
        delta2 = shifted - self._mean_shifted
        self._m2 = max(0.0, self._m2 + delta * delta2)
        if x < self._min_val:
            self._min_val = x
        if x > self._max_val:
            self._max_val = x

    def update_many(self, values: Iterable[float]) -> None:
        for val in values:
            self.update(val)

    def copy(self) -> ShiftedScalarAccumulator:
        clone = ShiftedScalarAccumulator(zero_var_eps=self._zero_var_eps)
        clone._count = self._count
        clone._anchor = self._anchor
        clone._mean_shifted = self._mean_shifted
        clone._m2 = self._m2
        clone._min_val = self._min_val
        clone._max_val = self._max_val
        return clone

    def merge(self, other: ShiftedScalarAccumulator) -> ShiftedScalarAccumulator:
        """Merge two independent accumulators without re-reading raw samples."""
        if other._count == 0:
            return self.copy()
        if self._count == 0:
            return other.copy()
        merged = ShiftedScalarAccumulator(zero_var_eps=min(self._zero_var_eps, other._zero_var_eps))
        n_a = self._count
        n_b = other._count
        n_total = n_a + n_b
        # Choose deterministic anchor and subtract anchors before shifted means
        # to prevent large-offset cancellation during parallel merge.
        new_anchor = min(self._anchor, other._anchor)
        mean_a = self._mean_shifted + (self._anchor - new_anchor)
        mean_b = other._mean_shifted + (other._anchor - new_anchor)
        delta = (other._anchor - self._anchor) + (other._mean_shifted - self._mean_shifted)
        merged._count = n_total
        merged._anchor = new_anchor
        merged._mean_shifted = (n_a * mean_a + n_b * mean_b) / n_total
        merged._m2 = max(0.0, self._m2 + other._m2 + (delta * delta) * (n_a * n_b / n_total))
        merged._min_val = min(self._min_val, other._min_val)
        merged._max_val = max(self._max_val, other._max_val)
        return merged

    def snapshot(self) -> ScalarMomentSnapshot:
        if self._count == 0:
            return ScalarMomentSnapshot(
                count=0,
                anchor=0.0,
                mean=0.0,
                m2=0.0,
                sample_variance=0.0,
                population_variance=0.0,
                std=0.0,
                min_val=0.0,
                max_val=0.0,
                is_zero_variance=True,
            )
        mean = self._anchor + self._mean_shifted
        pop_var = max(0.0, self._m2 / self._count)
        sample_var = max(0.0, self._m2 / (self._count - 1)) if self._count > 1 else 0.0
        std = math.sqrt(sample_var) if self._count > 1 else 0.0
        is_zero = self._count < 2 or pop_var <= self._zero_var_eps
        return ScalarMomentSnapshot(
            count=self._count,
            anchor=self._anchor,
            mean=mean,
            m2=self._m2,
            sample_variance=sample_var,
            population_variance=pop_var,
            std=std,
            min_val=self._min_val,
            max_val=self._max_val,
            is_zero_variance=is_zero,
        )


class ShiftedCovarianceAccumulator:
    """Single-pass anchor-shifted pairwise covariance estimator with parallel merge."""

    def __init__(self, channel_x: str, channel_y: str, zero_var_eps: float = 1e-12) -> None:
        self.channel_x = channel_x
        self.channel_y = channel_y
        self._zero_var_eps = zero_var_eps
        self._count: int = 0
        self._anchor_x: float = 0.0
        self._anchor_y: float = 0.0
        self._mean_x: float = 0.0
        self._mean_y: float = 0.0
        self._m2_x: float = 0.0
        self._m2_y: float = 0.0
        self._c_xy: float = 0.0

    @property
    def count(self) -> int:
        return self._count

    def update(self, x_val: float, y_val: float) -> None:
        x = _check_finite(x_val, self.channel_x)
        y = _check_finite(y_val, self.channel_y)
        if self._count == 0:
            self._count = 1
            self._anchor_x = x
            self._anchor_y = y
            self._mean_x = 0.0
            self._mean_y = 0.0
            self._m2_x = 0.0
            self._m2_y = 0.0
            self._c_xy = 0.0
            return
        self._count += 1
        sx = x - self._anchor_x
        sy = y - self._anchor_y
        dx = sx - self._mean_x
        dy = sy - self._mean_y
        self._mean_x += dx / self._count
        self._mean_y += dy / self._count
        dx2 = sx - self._mean_x
        dy2 = sy - self._mean_y
        self._m2_x = max(0.0, self._m2_x + dx * dx2)
        self._m2_y = max(0.0, self._m2_y + dy * dy2)
        self._c_xy += dx * dy2

    def copy(self) -> ShiftedCovarianceAccumulator:
        clone = ShiftedCovarianceAccumulator(
            self.channel_x,
            self.channel_y,
            zero_var_eps=self._zero_var_eps,
        )
        clone._count = self._count
        clone._anchor_x = self._anchor_x
        clone._anchor_y = self._anchor_y
        clone._mean_x = self._mean_x
        clone._mean_y = self._mean_y
        clone._m2_x = self._m2_x
        clone._m2_y = self._m2_y
        clone._c_xy = self._c_xy
        return clone

    def merge(self, other: ShiftedCovarianceAccumulator) -> ShiftedCovarianceAccumulator:
        if self.channel_x != other.channel_x or self.channel_y != other.channel_y:
            raise MomentsError(
                MomentsErrorCode.ERR_CHANNEL_MISMATCH,
                f"cannot merge ({self.channel_x}, {self.channel_y}) with "
                f"({other.channel_x}, {other.channel_y})",
            )
        if other._count == 0:
            return self.copy()
        if self._count == 0:
            return other.copy()
        merged = ShiftedCovarianceAccumulator(
            self.channel_x,
            self.channel_y,
            zero_var_eps=min(self._zero_var_eps, other._zero_var_eps),
        )
        n_a = self._count
        n_b = other._count
        n_total = n_a + n_b
        new_ax = min(self._anchor_x, other._anchor_x)
        new_ay = min(self._anchor_y, other._anchor_y)
        mx_a = self._mean_x + (self._anchor_x - new_ax)
        mx_b = other._mean_x + (other._anchor_x - new_ax)
        my_a = self._mean_y + (self._anchor_y - new_ay)
        my_b = other._mean_y + (other._anchor_y - new_ay)
        dx = (other._anchor_x - self._anchor_x) + (other._mean_x - self._mean_x)
        dy = (other._anchor_y - self._anchor_y) + (other._mean_y - self._mean_y)
        scale = (n_a * n_b) / n_total
        merged._count = n_total
        merged._anchor_x = new_ax
        merged._anchor_y = new_ay
        merged._mean_x = (n_a * mx_a + n_b * mx_b) / n_total
        merged._mean_y = (n_a * my_a + n_b * my_b) / n_total
        merged._m2_x = max(0.0, self._m2_x + other._m2_x + dx * dx * scale)
        merged._m2_y = max(0.0, self._m2_y + other._m2_y + dy * dy * scale)
        merged._c_xy = self._c_xy + other._c_xy + dx * dy * scale
        return merged

    def snapshot(self) -> CovarianceSnapshot:
        if self._count < 2:
            return CovarianceSnapshot(
                channel_x=self.channel_x,
                channel_y=self.channel_y,
                count=self._count,
                covariance=0.0,
                correlation=0.0,
            )
        cov = self._c_xy / (self._count - 1)
        denom_sq = self._m2_x * self._m2_y
        if denom_sq <= self._zero_var_eps * self._zero_var_eps:
            corr = 0.0
        else:
            corr = max(-1.0, min(1.0, self._c_xy / math.sqrt(denom_sq)))
        return CovarianceSnapshot(
            channel_x=self.channel_x,
            channel_y=self.channel_y,
            count=self._count,
            covariance=cov,
            correlation=corr,
        )


class MultivariateMomentEngine:
    """Pod-scoped streaming scalar, covariance, and cumulative energy moment engine."""

    def __init__(
        self,
        pod_id: str,
        covariance_pairs: Iterable[tuple[str, str]] = DEFAULT_COVARIANCE_PAIRS,
        zero_var_eps: float = 1e-12,
    ) -> None:
        self.pod_id = pod_id
        self._zero_var_eps = zero_var_eps
        self._pairs = tuple(covariance_pairs)
        self._scalars: dict[str, ShiftedScalarAccumulator] = {}
        self._covariances: dict[str, ShiftedCovarianceAccumulator] = {
            f"{cx}:{cy}": ShiftedCovarianceAccumulator(cx, cy, zero_var_eps=zero_var_eps)
            for cx, cy in self._pairs
        }
        self._energy_counter = ShiftedScalarAccumulator(zero_var_eps=zero_var_eps)

    def update(
        self,
        channel_values: Mapping[str, float],
        cumulative_energy_kwh: float | None = None,
    ) -> None:
        """Update all present finite channels and co-occurring covariance pairs."""
        for name, val in channel_values.items():
            acc = self._scalars.get(name)
            if acc is None:
                acc = ShiftedScalarAccumulator(zero_var_eps=self._zero_var_eps)
                self._scalars[name] = acc
            acc.update(val)
        for cx, cy in self._pairs:
            if cx in channel_values and cy in channel_values:
                key = f"{cx}:{cy}"
                self._covariances[key].update(channel_values[cx], channel_values[cy])
        if cumulative_energy_kwh is not None:
            self._energy_counter.update(cumulative_energy_kwh)

    def merge(self, other: MultivariateMomentEngine) -> MultivariateMomentEngine:
        """Associatively and commutatively merge two pod moment engines."""
        if self.pod_id != other.pod_id:
            raise MomentsError(
                MomentsErrorCode.ERR_POD_MISMATCH,
                f"cannot merge pod {self.pod_id!r} with {other.pod_id!r}",
            )
        all_pairs = list(dict.fromkeys(self._pairs + other._pairs))
        merged = MultivariateMomentEngine(
            pod_id=self.pod_id,
            covariance_pairs=all_pairs,
            zero_var_eps=min(self._zero_var_eps, other._zero_var_eps),
        )
        all_channels = sorted(set(self._scalars.keys()) | set(other._scalars.keys()))
        for name in all_channels:
            left = self._scalars.get(name)
            right = other._scalars.get(name)
            if left is not None and right is not None:
                merged._scalars[name] = left.merge(right)
            elif left is not None:
                merged._scalars[name] = left.copy()
            elif right is not None:
                merged._scalars[name] = right.copy()
        for key in set(self._covariances.keys()) | set(other._covariances.keys()):
            left_c = self._covariances.get(key)
            right_c = other._covariances.get(key)
            if left_c is not None and right_c is not None:
                merged._covariances[key] = left_c.merge(right_c)
            elif left_c is not None:
                merged._covariances[key] = left_c.copy()
            elif right_c is not None:
                merged._covariances[key] = right_c.copy()
        merged._energy_counter = self._energy_counter.merge(other._energy_counter)
        return merged

    def channel_snapshot(self, channel_name: str) -> ScalarMomentSnapshot:
        acc = self._scalars.get(channel_name)
        if acc is None:
            return ShiftedScalarAccumulator(zero_var_eps=self._zero_var_eps).snapshot()
        return acc.snapshot()

    def snapshot(self) -> VectorMomentSnapshot:
        return VectorMomentSnapshot(
            pod_id=self.pod_id,
            channels={k: v.snapshot() for k, v in sorted(self._scalars.items())},
            covariances={k: v.snapshot() for k, v in sorted(self._covariances.items())},
            energy_counter=(
                self._energy_counter.snapshot() if self._energy_counter.count > 0 else None
            ),
        )
