"""Cross-camera identity assignment.

Each camera produces its own local tracks; this layer gives the *same person*
one **global id** across all of them. It keeps a gallery of confirmed
identities, each with a running (EMA) appearance prototype, and assigns an
incoming track to the best-matching identity when the cosine similarity clears
a threshold and beats the runner-up by a margin — otherwise it mints a new
identity. The margin is what stops two look-alikes from being merged on a
single ambiguous frame.

Optionally the room can be treated as *closed* (a known number of people):
once the gallery is full, an unmatched track is assigned to its nearest
existing identity rather than minting a new one, which keeps the id count from
drifting when appearance is briefly poor.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Identity:
    global_id: int
    prototype: np.ndarray
    hits: int = 1


@dataclass
class CrossCameraGallery:
    match_threshold: float = 0.5     # min cosine to join an existing identity
    margin: float = 0.05             # best must beat runner-up by this
    ema: float = 0.7                 # prototype momentum on update
    max_identities: int = 0          # 0 = open world; >0 = closed room of N
    _next_id: int = 1
    identities: list[Identity] = field(default_factory=list)

    def _scores(self, vec: np.ndarray) -> list[float]:
        return [float(np.dot(vec, idn.prototype)) for idn in self.identities]

    def assign(self, vec: np.ndarray) -> int:
        """Return the global id for an appearance vector, minting if needed."""
        if not self.identities:
            return self._mint(vec)

        scores = self._scores(vec)
        order = np.argsort(scores)[::-1]
        best = int(order[0])
        best_score = scores[best]
        runner = scores[int(order[1])] if len(scores) > 1 else -1.0

        joins = best_score >= self.match_threshold and (best_score - runner) >= self.margin
        if joins:
            return self._update(best, vec)

        # No confident match. In a closed room that is already full, the track
        # must be one of the known people — attach to the nearest rather than
        # invent a person the room cannot contain.
        if self.max_identities and len(self.identities) >= self.max_identities:
            return self._update(best, vec)
        return self._mint(vec)

    def _mint(self, vec: np.ndarray) -> int:
        idn = Identity(global_id=self._next_id, prototype=vec.astype(np.float32))
        self.identities.append(idn)
        self._next_id += 1
        return idn.global_id

    def _update(self, index: int, vec: np.ndarray) -> int:
        idn = self.identities[index]
        blended = self.ema * idn.prototype + (1.0 - self.ema) * vec
        norm = float(np.linalg.norm(blended))
        idn.prototype = (blended / norm).astype(np.float32) if norm > 1e-8 else idn.prototype
        idn.hits += 1
        return idn.global_id
