"""Results, qualifying, lap times and pit stops via FastF1's Ergast client.

FastF1's normal ``Session.load()`` path downloads live-timing JSON, which is
HTTP 401 without F1 credentials. Its ``fastf1.ergast.Ergast`` client is a
separate, credential-free path against api.jolpi.ca (the Ergast successor),
and is what FastF1 itself uses for results. We therefore use FastF1 as the
single client library while avoiding the unavailable timing feed.
"""

from __future__ import annotations

import logging
import random
import time
from pathlib import Path
from typing import Any, Callable

import fastf1
import pandas as pd
import requests
from fastf1.ergast import Ergast
from fastf1.exceptions import ErgastInvalidRequestError, ErgastJsonError

from ..config import Config

LOG = logging.getLogger("f1predict")


class FastF1ErgastSource:
    name = "fastf1_ergast"

    def __init__(self, config: Config):
        self.config = config
        cache_dir = config.paths.raw / "fastf1_cache"
        cache_dir.mkdir(parents=True, exist_ok=True)
        if not config.http_cache:
            # Only the HTTP cache may hide a just-finished session; stage-2
            # parsed caches are not used by the Ergast client.
            (cache_dir / "fastf1_http_cache.sqlite").unlink(missing_ok=True)
            LOG.info("HTTP cache disabled for this run")
        fastf1.Cache.enable_cache(str(cache_dir), ignore_version=True)
        fastf1.set_log_level("ERROR")
        self._ergast = Ergast()

    # ------------------------------------------------------------------
    # Low-level request handling
    # ------------------------------------------------------------------
    def _retry(self, fn: Callable[[], Any], *, what: str) -> Any:
        last: Exception | None = None
        for attempt in range(self.config.retries + 1):
            try:
                result = fn()
                time.sleep(self.config.request_pause_s)
                return result
            except (ErgastInvalidRequestError, ErgastJsonError, requests.RequestException) as exc:
                last = exc
                if attempt >= self.config.retries:
                    break
                delay = self.config.retry_backoff_s * (2**attempt) + random.uniform(0, 0.5)
                LOG.warning("%s failed (%s); retry %d/%d in %.1fs",
                            what, exc.__class__.__name__, attempt + 1,
                            self.config.retries, delay)
                time.sleep(delay)
        assert last is not None
        raise last

    @staticmethod
    def _frames(resp) -> list[pd.DataFrame]:
        content = getattr(resp, "content", None)
        if content is None:
            if isinstance(resp, pd.DataFrame):
                return [resp]
            return []
        if isinstance(content, pd.DataFrame):
            return [content]
        return [pd.DataFrame(df) for df in content]

    def _simple(self, fn: Callable[..., Any], *, what: str, **kwargs) -> pd.DataFrame:
        resp = self._retry(lambda: fn(**kwargs), what=what)
        return pd.DataFrame(resp).copy()

    def _multi(self, fn: Callable[..., Any], *, what: str, **kwargs) -> pd.DataFrame:
        resp = self._retry(lambda: fn(**kwargs), what=what)
        frames = self._frames(resp)
        total = getattr(resp, "total_results", None)
        total = int(total) if total is not None else None
        while total is not None and sum(len(f) for f in frames) < total:
            try:
                resp = self._retry(resp.get_next_result_page, what=f"{what} (page)")
            except ValueError:
                break
            page = self._frames(resp)
            if not page or not any(len(f) for f in page):
                break
            frames.extend(page)
        if not frames:
            return pd.DataFrame()
        out = pd.concat(frames, ignore_index=True)
        if total is not None and len(out) < total:
            LOG.warning("%s: got %d/%d rows (pagination stopped early)", what, len(out), total)
        return out

    # ------------------------------------------------------------------
    # Calendar and dimensions
    # ------------------------------------------------------------------
    def schedule(self, season: int) -> pd.DataFrame:
        """FastF1 event schedule, including session start times and format."""
        return self._simple(
            lambda: fastf1.get_event_schedule(season, include_testing=True),
            what=f"event schedule {season}",
        )

    def race_schedule(self, season: int) -> pd.DataFrame:
        """Ergast schedule (adds circuitId, which FastF1's schedule lacks)."""
        return self._simple(
            lambda: self._ergast.get_race_schedule(season, limit=self.config.page_size),
            what=f"ergast schedule {season}",
        )

    def drivers(self, season: int) -> pd.DataFrame:
        # The default page size is 30; 2026 has 32 registered drivers, so an
        # explicit limit is required or the last entries (e.g. Verstappen)
        # silently disappear from the dimension.
        return self._simple(
            lambda: self._ergast.get_driver_info(season=season, limit=self.config.page_size),
            what=f"drivers {season}",
        )

    def constructors(self, season: int) -> pd.DataFrame:
        return self._simple(
            lambda: self._ergast.get_constructor_info(season=season, limit=self.config.page_size),
            what=f"constructors {season}",
        )

    def circuits(self, season: int) -> pd.DataFrame:
        return self._simple(
            lambda: self._ergast.get_circuits(season=season, limit=self.config.page_size),
            what=f"circuits {season}",
        )

    # ------------------------------------------------------------------
    # Session facts
    # ------------------------------------------------------------------
    def race_results(self, season: int, round_no: int) -> pd.DataFrame:
        return self._multi(
            self._ergast.get_race_results,
            what=f"{season} R{round_no} race results",
            season=season,
            round=round_no,
            limit=self.config.page_size,
        )

    def qualifying_results(self, season: int, round_no: int) -> pd.DataFrame:
        return self._multi(
            self._ergast.get_qualifying_results,
            what=f"{season} R{round_no} qualifying results",
            season=season,
            round=round_no,
            limit=self.config.page_size,
        )

    def sprint_results(self, season: int, round_no: int) -> pd.DataFrame:
        return self._multi(
            self._ergast.get_sprint_results,
            what=f"{season} R{round_no} sprint results",
            season=season,
            round=round_no,
            limit=self.config.page_size,
        )

    def lap_times(self, season: int, round_no: int) -> pd.DataFrame:
        return self._multi(
            self._ergast.get_lap_times,
            what=f"{season} R{round_no} lap times",
            season=season,
            round=round_no,
            limit=self.config.page_size,
        )

    def pit_stops(self, season: int, round_no: int) -> pd.DataFrame:
        return self._multi(
            self._ergast.get_pit_stops,
            what=f"{season} R{round_no} pit stops",
            season=season,
            round=round_no,
            limit=self.config.page_size,
        )


def cache_dir_for(config: Config) -> Path:
    return config.paths.raw / "fastf1_cache"
