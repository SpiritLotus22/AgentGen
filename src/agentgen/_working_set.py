"""Distinct full prefix pages in trailing windows on an external request schedule."""

from collections import Counter

from pydantic import Field, StrictInt, model_validator

from .schema import Model

Bounds = tuple[StrictInt, StrictInt]


class WorkingSet(Model):
    window_us: StrictInt = Field(gt=0)
    peak_tokens: Bounds | None = None
    p95_tokens: Bounds | None = None

    @model_validator(mode="after")
    def ordered(self):
        for bounds in (self.peak_tokens, self.p95_tokens):
            if bounds and not 0 <= bounds[0] <= bounds[1]:
                raise ValueError("expected nonnegative ordered working set bounds")
        return self


def p95(values):
    """Exact nearest rank, including for integer token counts above 2**53."""
    return sorted(values)[(95 * len(values) - 1) // 100] if values else None


def working_set(paths, starts, order, window, size, capacity):
    """Count paths once per active page. Sample once per distinct arrival timestamp."""
    active = Counter()
    first = 0
    samples = []
    for slot, index in enumerate(order):
        now = starts[slot]
        while starts[first] <= now - window:
            for page in paths[order[first]]:
                active[page] -= 1
                if not active[page]:
                    del active[page]
            first += 1
        active.update(paths[index])
        if slot + 1 == len(starts) or starts[slot + 1] != now:
            samples.append(len(active) * size)
    return {
        "windows": len(samples),
        "peak_tokens": max(samples),
        "p95_tokens": p95(samples),
        "mean_tokens": sum(samples) / len(samples),
        "over_capacity_windows": sum(v > capacity * size for v in samples),
    }
