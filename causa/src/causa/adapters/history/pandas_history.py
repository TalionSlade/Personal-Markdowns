"""Pandas-backed observation history.

Append-only DataFrame with O(1) appends amortised via row-buffering.  The
buffer is flushed to the DataFrame on first read so callers see a single
authoritative snapshot.

Memory note: at SWE-bench scale (≤ ~10k decisions per evaluation run) this
fits comfortably in RAM.  For longer runs the windowed view
(:meth:`window`) keeps DoWhy queries fast.
"""

from __future__ import annotations

import threading
from collections.abc import Iterable
from typing import Any

import pandas as pd


class PandasObservationHistory:
    """In-memory append-only history of SCM observations.

    Guarded by an internal lock so multiple agent instances sharing one
    history (e.g. concurrent tasks within an evaluation-runner arm) can
    read/write safely. Evaluation order across threads is still
    non-deterministic — this only guarantees no corruption, not a fixed
    accumulation order.

    Notes
    -----
    Schema:
        The DataFrame's columns are the SCM's variable names.  Schema is
        established on first :meth:`append` from the keys of the first
        observation; subsequent appends are checked for schema equality.
    """

    def __init__(self, *, schema: Iterable[str] | None = None) -> None:
        self._schema: list[str] | None = list(schema) if schema is not None else None
        self._schema_explicit: bool = schema is not None
        self._rows: list[dict[str, Any]] = []
        self._df_cache: pd.DataFrame | None = None
        self._lock = threading.Lock()

    # ── reads ──────────────────────────────────────────────────────────────

    @property
    def n_observations(self) -> int:
        with self._lock:
            return len(self._rows)

    def as_dataframe(self) -> pd.DataFrame:
        with self._lock:
            if self._df_cache is not None and len(self._df_cache) == len(self._rows):
                return self._df_cache
            df = pd.DataFrame(self._rows, columns=self._schema) if self._rows else pd.DataFrame(
                columns=self._schema or [],
            )
            self._df_cache = df
            return df

    def window(self, k: int) -> pd.DataFrame:
        if k <= 0:
            raise ValueError(f"window size must be positive, got {k}")
        with self._lock:
            if k >= len(self._rows):
                rows_snapshot = list(self._rows)
            else:
                rows_snapshot = self._rows[-k:]
        return pd.DataFrame(rows_snapshot, columns=self._schema)

    # ── writes ─────────────────────────────────────────────────────────────

    def append(self, observation: dict[str, Any]) -> None:
        with self._lock:
            self._rows.append(self._validate(observation))
            self._df_cache = None

    def append_many(self, observations: list[dict[str, Any]]) -> None:
        with self._lock:
            rows = [self._validate(o) for o in observations]
            self._rows.extend(rows)
            self._df_cache = None

    def clear(self) -> None:
        with self._lock:
            self._rows.clear()
            self._df_cache = None

    # ── helpers ────────────────────────────────────────────────────────────

    def _validate(self, observation: dict[str, Any]) -> dict[str, Any]:
        if self._schema is None:
            self._schema = list(observation.keys())
            return dict(observation)
        obs_keys = set(observation.keys())
        schema_keys = set(self._schema)
        extra = obs_keys - schema_keys
        if extra:
            raise ValueError(f"observation schema mismatch: extra={extra}")
        missing = schema_keys - obs_keys
        if missing:
            if not self._schema_explicit:
                raise ValueError(
                    f"observation schema mismatch: missing={missing}, extra=set()"
                )
            # Pre-declared schema: fill missing columns with NaN so partial
            # observations (e.g. base-agent steps that omit latent mediators)
            # are stored without crashing; the estimator's NaN mask drops them.
            padded = dict(observation)
            for col in missing:
                padded[col] = float("nan")
            return padded
        return dict(observation)

    def __repr__(self) -> str:
        return f"PandasObservationHistory(n={self.n_observations}, schema={self._schema})"
