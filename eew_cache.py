"""Shared Redis cache and single-admin leader lock for the EEW Streamlit app."""
from __future__ import annotations

import json
import time
from typing import Any

import redis
import streamlit as st

RUNNING_KEY = "eew:control:running"
LOCK_KEY = "eew:leader:lock"
LOCK_TTL_SECONDS = 20
CACHE_TTL_SECONDS = 900


@st.cache_resource
def get_redis():
    url = st.secrets.get("REDIS_URL", "").strip()
    if not url:
        raise RuntimeError("尚未設定 REDIS_URL")
    client = redis.Redis.from_url(
        url,
        decode_responses=True,
        socket_connect_timeout=5,
        socket_timeout=5,
        health_check_interval=30,
    )
    client.ping()
    return client


def cache_key_for(path: str) -> str | None:
    clean = "/" + path.lstrip("/")
    if clean == "/health":
        return "eew:snapshot:health"
    if clean == "/api/v1/stations":
        return "eew:snapshot:stations"
    if clean == "/api/v1/metrics":
        return "eew:snapshot:metrics"
    if clean == "/api/v1/upload-status":
        return "eew:snapshot:upload-status"
    prefix = "/api/v1/waveforms/"
    if clean.startswith(prefix):
        station_id = clean[len(prefix):].split("/", 1)[0]
        if station_id and station_id.replace("-", "").replace("_", "").isalnum():
            return f"eew:snapshot:waveform:{station_id}"
    return None


def write_snapshot(key: str, data: Any, elapsed_ms: float | None = None, error: str | None = None):
    payload = {
        "data": data,
        "error": error,
        "elapsed_ms": elapsed_ms,
        "updated_at": time.time(),
    }
    get_redis().set(key, json.dumps(payload, ensure_ascii=False, separators=(",", ":")))


def read_snapshot(path: str):
    key = cache_key_for(path)
    if not key:
        return None, "不支援的快取路徑", None
    raw = get_redis().get(key)
    if not raw:
        return None, "快取尚未建立，請等待管理者啟動資料更新", None
    try:
        payload = json.loads(raw)
    except (TypeError, json.JSONDecodeError):
        return None, "Redis 快取格式錯誤", None
    age = max(0.0, time.time() - float(payload.get("updated_at", time.time())))
    error = payload.get("error")
    if error:
        return payload.get("data"), error, payload.get("elapsed_ms")
    return payload.get("data"), None, payload.get("elapsed_ms")


def is_running() -> bool:
    r = get_redis()
    return r.get(RUNNING_KEY) == "1" and bool(r.exists(LOCK_KEY))


def acquire_leader(owner: str) -> bool:
    r = get_redis()
    acquired = bool(r.set(LOCK_KEY, owner, nx=True, ex=LOCK_TTL_SECONDS))
    if acquired:
        r.set(RUNNING_KEY, "1")
    return acquired


def renew_leader(owner: str) -> bool:
    script = "if redis.call('get', KEYS[1]) == ARGV[1] then return redis.call('expire', KEYS[1], ARGV[2]) else return 0 end"
    return bool(get_redis().eval(script, 1, LOCK_KEY, owner, LOCK_TTL_SECONDS))


def release_leader(owner: str):
    script = "if redis.call('get', KEYS[1]) == ARGV[1] then return redis.call('del', KEYS[1]) else return 0 end"
    get_redis().eval(script, 1, LOCK_KEY, owner)


def stop_globally(owner: str | None = None):
    r = get_redis()
    r.set(RUNNING_KEY, "0")
    if owner:
        release_leader(owner)


def merge_waveform_snapshots(old: dict | None, new: dict, keep_seconds: int = 200) -> dict:
    """Merge Z/N/E values by timestamp and retain the newest 200 seconds."""
    from datetime import datetime, timezone
    import pandas as pd

    def unpack(payload):
        p = payload.get("data", payload) if isinstance(payload, dict) else {}
        comps = p.get("components", {}) if isinstance(p, dict) else {}
        if not isinstance(comps, dict):
            comps = {}
        return p, comps

    old_payload, old_comps = unpack(old or {})
    new_payload, new_comps = unpack(new or {})
    merged = dict(new_payload)
    merged_components = {}

    def ts_sort_value(value):
        try:
            return float(value)
        except (TypeError, ValueError):
            dt = pd.to_datetime(value, utc=True, errors="coerce")
            if pd.isna(dt):
                return float("-inf")
            return dt.timestamp()

    for axis in ("Z", "N", "E"):
        points = {}
        for comp in (old_comps.get(axis, {}), new_comps.get(axis, {})):
            if not isinstance(comp, dict):
                continue
            vals = comp.get("data") or []
            times = comp.get("timestamps") or []
            for t, v in zip(times, vals):
                points[str(t)] = (t, v)
        ordered = sorted(points.values(), key=lambda item: ts_sort_value(item[0]))
        if ordered:
            latest = ts_sort_value(ordered[-1][0])
            cutoff = latest - keep_seconds
            ordered = [item for item in ordered if ts_sort_value(item[0]) >= cutoff]
        template = new_comps.get(axis) if isinstance(new_comps.get(axis), dict) else old_comps.get(axis, {})
        merged_components[axis] = {
            **(template if isinstance(template, dict) else {}),
            "timestamps": [item[0] for item in ordered],
            "data": [item[1] for item in ordered],
        }

    merged["components"] = merged_components
    merged.setdefault("station", new_payload.get("station") or old_payload.get("station"))
    merged.setdefault("sampling_rate", new_payload.get("sampling_rate") or old_payload.get("sampling_rate") or 20.0)
    return merged
