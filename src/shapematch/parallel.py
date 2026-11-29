"""Parallel candidate scoring over a process pool.

Descriptor computation for independent candidates is embarrassingly parallel.
Workers each load/compute (via the cache) a candidate descriptor and score it
against the shared target descriptor. ``workers == 1`` runs serially in-process,
which keeps debugging and tests deterministic; serial and parallel paths produce
identical rankings.
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from multiprocessing import Pool
from pathlib import Path

from .cache import DescriptorCache
from .config import MatchParams
from .descriptors import compute_descriptor
from .loader import load_polygon
from .matching import pairwise_score
from .types import Descriptor, MatchResult


@dataclass(frozen=True)
class _Job:
    """Everything a worker needs to score one candidate. Must be picklable."""

    candidate_path: Path
    target: Descriptor
    params: MatchParams
    cache_dir: Path | None


class ParallelExecutor:
    """Runs :func:`pairwise_score` across candidates, serially or pooled."""

    def __init__(self, workers: int | None = None) -> None:
        self._workers = workers if workers is not None else (os.cpu_count() or 1)

    def map_scores(
        self,
        target: Descriptor,
        candidate_paths: list[Path],
        params: MatchParams,
        cache_dir: Path | None,
        *,
        progress: bool = False,
    ) -> list[MatchResult]:
        """Score every candidate and return results (unordered by caller)."""
        jobs = [_Job(path, target, params, cache_dir) for path in candidate_paths]
        if self._workers == 1:
            return list(_serial_map(jobs, progress=progress))
        chunksize = max(1, len(jobs) // (self._workers * 4))
        with Pool(processes=self._workers) as pool:
            it = pool.imap_unordered(_run_job, jobs, chunksize=chunksize)
            return list(_wrap_progress(it, total=len(jobs), progress=progress))


def _serial_map(jobs: list[_Job], *, progress: bool) -> list[MatchResult]:
    """Run jobs serially, optionally showing a progress bar."""
    it = (_run_job(job) for job in jobs)
    return list(_wrap_progress(it, total=len(jobs), progress=progress))


def _wrap_progress(
    it: object, *, total: int, progress: bool
) -> object:
    """Wrap an iterator with tqdm if ``progress`` is True and tqdm is available."""
    if not progress:
        return it
    try:
        from tqdm import tqdm  # type: ignore[import-untyped]

        return tqdm(it, total=total, file=sys.stderr, unit="cand", dynamic_ncols=True)
    except ImportError:  # pragma: no cover
        return it


def _run_job(job: _Job) -> MatchResult:
    """Top-level worker function (picklable): compute + score one candidate."""
    candidate = _candidate_descriptor(job)
    return pairwise_score(job.candidate_path, job.target, candidate, job.params)


def _candidate_descriptor(job: _Job) -> Descriptor:
    """Resolve a candidate's descriptor, using the cache when enabled."""
    if job.cache_dir is None:
        shape = load_polygon(job.candidate_path, job.params.svg_samples)
        return compute_descriptor(shape, job.params)
    cache = DescriptorCache(job.cache_dir)
    return cache.get_or_compute(job.candidate_path, job.params, load_polygon, compute_descriptor)
