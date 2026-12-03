"""Generate detector error patterns from training-partition residuals."""

from dataclasses import dataclass

import numpy as np

from lightcorrect import Vertebra


def extent(xy):
    return max(float(np.ptp(xy, axis=0).max()), 24.0)


def hard_offsets(vectors):
    vectors = np.asarray(vectors, dtype=np.float32).reshape(-1, 2)
    lengths = np.linalg.norm(vectors, axis=1)
    usable = lengths > 1e-4
    if not usable.any():
        raise ValueError("Correction augmentation needs nonzero errors from cached training predictions")
    hard = usable & (lengths >= np.quantile(lengths[usable], .9))
    # Keep synthetic coordinates near the annotated vertebra; class reassignment is a separate task.
    return vectors[hard] * np.minimum(1, .75 / lengths[hard, None])


@dataclass(frozen=True)
class CorrectionNoise:
    shared: np.ndarray
    isolated: np.ndarray

    @classmethod
    def fit(cls, cases):
        shared, isolated = [], []
        for case in cases:
            for example in case.examples.values():
                known = example.truth[example.visible]
                residual = (example.prediction.xy[example.visible] - known) / extent(known)
                center = np.median(residual, axis=0)
                deviation = residual - center
                shared.append(center)
                isolated.append(deviation[np.argmax(np.linalg.norm(deviation, axis=1))])
        return cls(hard_offsets(shared), hard_offsets(isolated))

    def apply(self, example, shape, rng, *, kind):
        original, truth, visible = example.prediction, example.truth, example.visible
        scale = extent(truth[visible])
        # Retain a small amount of actual detector error in all uncorrupted corners.
        small = original.xy[visible] - truth[visible]
        lengths = np.linalg.norm(small, axis=1, keepdims=True)
        small = small * np.minimum(.2, .035 * scale / np.maximum(lengths, 1e-6))
        if kind == "shared":
            small += self.shared[rng.integers(len(self.shared))] * scale
        elif kind == "isolated":
            corner = rng.integers(len(small))
            small[corner] = self.isolated[rng.integers(len(self.isolated))] * scale
        else:
            raise ValueError(f"Unknown correction noise: {kind}")
        xy = original.xy.copy()
        xy[visible] = np.clip(truth[visible] + small, 0, np.array(shape[::-1], dtype=np.float32))
        return Vertebra(xy, original.confidence, original.locked)
