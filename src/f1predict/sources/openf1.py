"""Optional OpenF1 client.

OpenF1's free tier is rate-limited to **3 requests/second and 30 requests/minute**
(unauthenticated). The client therefore:
- spaces every network request by a configurable minimum interval (default 2.1 s);
- honours ``Retry-After`` and uses exponential backoff on 429/5xx;
- caches historical responses on disk (JSON), so a resumed backfill does not
  re-request the same session.

A live session can return HTTP 401 for anonymous access; callers must treat
``OpenF1Unavailable`` as a normal, expected condition.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import time
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any

import pandas as pd
import requests

LOG = logging.getLogger("f1predict")


class OpenF1Unavailable(RuntimeError):
    """Raised when OpenF1 refuses anonymous access (e.g. a live session)."""


class OpenF1Client:
    def __init__(
        self,
        base_url: str = "https://api.openf1.org/v1",
        *,
        timeout: float = 30,
        retries: int = 6,
        request_interval_s: float = 2.1,
        backoff_base_s: float = 5.0,
        backoff_max_s: float = 120.0,
        cache_dir: str | Path | None = None,
        cache: bool = True,
    ):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.retries = retries
        self.request_interval_s = max(0.0, float(request_interval_s))
        self.backoff_base_s = max(0.1, float(backoff_base_s))
        self.backoff_max_s = max(self.backoff_base_s, float(backoff_max_s))
        self.cache = cache
        self.cache_dir = Path(cache_dir) if cache_dir else None
        if self.cache_dir:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.session = requests.Session()
        self.session.headers.update({"User-Agent": "f1-predictor/0.1"})
        self._last_request_at = 0.0
        self._network_requests = 0
        self._cache_hits = 0

    # ------------------------------------------------------------------
    # Cache and pacing
    # ------------------------------------------------------------------
    def _cache_path(self, endpoint: str, params: dict[str, Any] | None) -> Path | None:
        if not self.cache or self.cache_dir is None:
            return None
        payload = json.dumps(
            {"endpoint": endpoint, "params": params or {}}, sort_keys=True, default=str
        )
        digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()
        return self.cache_dir / f"{digest}.json"

    def _read_cache(self, path: Path | None) -> list[dict] | None:
        if path is None or not path.exists():
            return None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, list):
                self._cache_hits += 1
                LOG.debug("OpenF1 cache hit: %s", path.name)
                return data
        except (OSError, ValueError):
            return None
        return None

    def _write_cache(self, path: Path | None, payload: list[dict]) -> None:
        if path is None:
            return
        tmp = path.with_suffix(".json.tmp")
        try:
            tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
            os.replace(tmp, path)
        except OSError as exc:
            LOG.debug("OpenF1 cache write failed: %s", exc)
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass

    def _throttle(self) -> None:
        """Space network calls to stay below 30 requests/minute."""
        if self.request_interval_s <= 0:
            return
        now = time.monotonic()
        wait = self.request_interval_s - (now - self._last_request_at)
        if wait > 0:
            time.sleep(wait)
        self._last_request_at = time.monotonic()

    @staticmethod
    def _retry_after_seconds(resp: requests.Response) -> float | None:
        raw = resp.headers.get("Retry-After")
        if not raw:
            return None
        raw = raw.strip()
        try:
            return max(0.0, float(raw))
        except ValueError:
            try:
                when = parsedate_to_datetime(raw)
                if when.tzinfo is None:
                    when = when.replace(tzinfo=timezone.utc)
                return max(0.0, (when - datetime.now(timezone.utc)).total_seconds())
            except (TypeError, ValueError):
                return None

    def _backoff(self, attempt: int, resp: requests.Response | None = None) -> float:
        header = self._retry_after_seconds(resp) if resp is not None else None
        exp = min(self.backoff_max_s, self.backoff_base_s * (2 ** attempt))
        return max(header or 0.0, exp)

    # ------------------------------------------------------------------
    # HTTP
    # ------------------------------------------------------------------
    def _get(self, endpoint: str, params: dict[str, Any] | None = None) -> list[dict]:
        path = self._cache_path(endpoint, params)
        cached = self._read_cache(path)
        if cached is not None:
            return cached

        url = f"{self.base_url}/{endpoint.lstrip('/')}"
        last: Exception | None = None
        for attempt in range(self.retries + 1):
            self._throttle()
            try:
                self._network_requests += 1
                resp = self.session.get(url, params=params or {}, timeout=self.timeout)
                if resp.status_code == 401:
                    detail = ""
                    try:
                        detail = resp.json().get("detail", "")
                    except Exception:
                        detail = resp.text[:200]
                    raise OpenF1Unavailable(detail or "HTTP 401 from OpenF1")
                if resp.status_code == 429:
                    if attempt >= self.retries:
                        raise requests.HTTPError("429 Too Many Requests", response=resp)
                    delay = self._backoff(attempt, resp)
                    LOG.warning(
                        "OpenF1 %s rate-limited (429); retry %d/%d in %.0fs",
                        endpoint, attempt + 1, self.retries, delay,
                    )
                    time.sleep(delay)
                    continue
                if resp.status_code >= 500:
                    if attempt >= self.retries:
                        resp.raise_for_status()
                    delay = self._backoff(attempt, resp)
                    LOG.warning(
                        "OpenF1 %s server error %d; retry %d/%d in %.0fs",
                        endpoint, resp.status_code, attempt + 1, self.retries, delay,
                    )
                    time.sleep(delay)
                    continue
                resp.raise_for_status()
                payload = resp.json()
                if isinstance(payload, dict):
                    raise OpenF1Unavailable(str(payload.get("detail", payload))[:300])
                if not isinstance(payload, list):
                    raise ValueError(f"OpenF1 {endpoint} returned {type(payload).__name__}, expected list")
                self._write_cache(path, payload)
                return payload
            except OpenF1Unavailable:
                raise
            except (requests.RequestException, ValueError) as exc:
                last = exc
                if attempt >= self.retries:
                    break
                delay = self._backoff(attempt, getattr(exc, "response", None))
                LOG.warning(
                    "OpenF1 %s failed (%s); retry %d/%d in %.0fs",
                    endpoint, exc, attempt + 1, self.retries, delay,
                )
                time.sleep(delay)
        assert last is not None
        raise last

    # ------------------------------------------------------------------
    def sessions(self, year: int) -> list[dict]:
        return self._get("sessions", {"year": year})

    def drivers(self, session_key: int) -> list[dict]:
        return self._get("drivers", {"session_key": session_key})

    def laps(self, session_key: int) -> list[dict]:
        return self._get("laps", {"session_key": session_key})

    def stints(self, session_key: int) -> list[dict]:
        return self._get("stints", {"session_key": session_key})

    def weather(self, session_key: int) -> list[dict]:
        return self._get("weather", {"session_key": session_key})

    def race_control(self, session_key: int) -> list[dict]:
        return self._get("race_control", {"session_key": session_key})

    def pit(self, session_key: int) -> list[dict]:
        return self._get("pit", {"session_key": session_key})


SESSION_CODE_BY_NAME = {
    "practice 1": "FP1",
    "practice 2": "FP2",
    "practice 3": "FP3",
    "sprint qualifying": "SQ",
    "sprint shootout": "SQ",
    "sprint": "S",
    "qualifying": "Q",
    "race": "R",
}


def map_openf1_sessions(
    sessions: list[dict], dim_session: pd.DataFrame, *, tolerance_hours: float = 6.0
) -> pd.DataFrame:
    """Map OpenF1 sessions to our stable ``session_id`` by code + nearest start."""
    if not sessions or dim_session.empty:
        return pd.DataFrame(columns=["session_id", "session_key", "session_name", "date_start"])
    ds = dim_session.copy()
    ds["start_utc"] = pd.to_datetime(ds["start_utc"], utc=True)
    rows = []
    for s in sessions:
        name = str(s.get("session_name", "")).strip().lower()
        code = SESSION_CODE_BY_NAME.get(name)
        if code is None:
            continue
        try:
            start = pd.to_datetime(s.get("date_start"), utc=True)
        except Exception:
            continue
        candidates = ds[ds["session_type"].astype(str) == code].copy()
        if candidates.empty:
            continue
        delta = (candidates["start_utc"] - start).abs()
        candidates = candidates[delta <= pd.Timedelta(hours=tolerance_hours)]
        if candidates.empty:
            continue
        delta = (candidates["start_utc"] - start).abs()
        best = candidates.loc[delta.idxmin()]
        rows.append(
            {
                "session_id": best["session_id"],
                "session_key": int(s["session_key"]),
                "session_name": s.get("session_name", ""),
                "date_start": start,
            }
        )
    return pd.DataFrame(rows).drop_duplicates(subset=["session_id"], keep="first")
