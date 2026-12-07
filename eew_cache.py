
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
READ_CACHE_TTL_SECONDS = 2


@st.cache_resource
def get_redis():
    """每個 Streamlit 執行環境共用 Redis client。"""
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
    """將 API 路徑轉換為 Redis Snapshot Key。"""
    clean = "/" + path.lstrip("/")

    fixed_keys = {
        "/health": "eew:snapshot:health",
        "/api/v1/stations": "eew:snapshot:stations",
        "/api/v1/metrics": "eew:snapshot:metrics",
        "/api/v1/upload-status": "eew:snapshot:upload-status",
    }

    if clean in fixed_keys:
        return fixed_keys[clean]

    prefix = "/api/v1/waveforms/"

    if clean.startswith(prefix):
        station_id = clean[len(prefix):].split("/", 1)[0]

        if (
            station_id
            and station_id.replace("-", "").replace("_", "").isalnum()
        ):
            return f"eew:snapshot:waveform:{station_id}"

    return None


def write_snapshot(
    key: str,
    data: Any,
    elapsed_ms: float | None = None,
    error: str | None = None,
):
    """寫入快取，不設定 TTL，保留最後一次成功資料。"""
    payload = {
        "data": data,
        "error": error,
        "elapsed_ms": elapsed_ms,
        "updated_at": time.time(),
    }

    get_redis().set(
        key,
        json.dumps(
            payload,
            ensure_ascii=False,
            separators=(",", ":"),
        ),
    )


def _decode_snapshot(raw):
    if not raw:
        return None, "快取尚未建立，請等待管理者啟動資料更新", None

    try:
        payload = json.loads(raw)
    except (TypeError, json.JSONDecodeError):
        return None, "Redis 快取格式錯誤", None

    return (
        payload.get("data"),
        payload.get("error"),
        payload.get("elapsed_ms"),
    )


@st.cache_data(ttl=READ_CACHE_TTL_SECONDS, show_spinner=False)
def read_snapshot(path: str):
    """讀取單一 Snapshot。"""
    key = cache_key_for(path)

    if not key:
        return None, "不支援的快取路徑", None

    raw = get_redis().get(key)
    return _decode_snapshot(raw)


@st.cache_data(ttl=READ_CACHE_TTL_SECONDS, show_spinner=False)
def read_snapshots(paths: tuple[str, ...]):
    """一次 MGET 讀取多份 Snapshot。"""
    keys = [cache_key_for(path) for path in paths]

    if any(key is None for key in keys):
        return [
            (None, "不支援的快取路徑", None)
            for _ in paths
        ]

    raw_values = get_redis().mget(keys)

    return [
        _decode_snapshot(raw)
        for raw in raw_values
    ]


@st.cache_data(ttl=READ_CACHE_TTL_SECONDS, show_spinner=False)
def is_running() -> bool:
    """一次 MGET 檢查更新旗標與 Leader Lock。"""
    running, lock_owner = get_redis().mget(
        [RUNNING_KEY, LOCK_KEY]
    )

    return running == "1" and bool(lock_owner)


def acquire_leader(owner: str) -> bool:
    """原子取得 Leader Lock 並啟動更新。"""
    script = """
    if redis.call('SET', KEYS[1], ARGV[1], 'NX', 'EX', ARGV[2]) then
        redis.call('SET', KEYS[2], '1')
        return 1
    end
    return 0
    """

    result = get_redis().eval(
        script,
        2,
        LOCK_KEY,
        RUNNING_KEY,
        owner,
        LOCK_TTL_SECONDS,
    )

    return bool(result)


def renew_leader(owner: str) -> bool:
    """只有有效 Leader 才能續租。"""
    script = """
    if redis.call('GET', KEYS[2]) ~= '1' then
        return 0
    end

    if redis.call('GET', KEYS[1]) == ARGV[1] then
        return redis.call('EXPIRE', KEYS[1], ARGV[2])
    end

    return 0
    """

    result = get_redis().eval(
        script,
        2,
        LOCK_KEY,
        RUNNING_KEY,
        owner,
        LOCK_TTL_SECONDS,
    )

    return bool(result)


def release_leader(owner: str):
    """只允許 Lock 持有者釋放自己的 Lock。"""
    script = """
    if redis.call('GET', KEYS[1]) == ARGV[1] then
        return redis.call('DEL', KEYS[1])
    end

    return 0
    """

    get_redis().eval(
        script,
        1,
        LOCK_KEY,
        owner,
    )


def stop_globally(owner: str | None = None):
    """全域停止更新並刪除 Leader Lock。"""
    script = """
    redis.call('SET', KEYS[1], '0')
    redis.call('DEL', KEYS[2])
    return 1
    """

    get_redis().eval(
        script,
        2,
        RUNNING_KEY,
        LOCK_KEY,
    )

    # 清除目前 Streamlit Runtime 的本地讀取快取。
    is_running.clear()
    read_snapshot.clear()
    read_snapshots.clear()


def merge_waveform_snapshots(
    old: dict | None,
    new: dict,
    keep_seconds: int = 200,
) -> dict:
    """合併 Z/N/E 波形，保留最新指定秒數。"""
    import pandas as pd

    def unpack(payload):
        p = (
            payload.get("data", payload)
            if isinstance(payload, dict)
            else {}
        )

        if not isinstance(p, dict):
            return {}, {}

        comps = p.get("components")

        if not isinstance(comps, dict):
            comps = {
                axis: p.get(axis)
                for axis in ("Z", "N", "E")
                if isinstance(p.get(axis), dict)
            }

        return p, comps if isinstance(comps, dict) else {}

    old_payload, old_comps = unpack(old or {})
    new_payload, new_comps = unpack(new or {})

    merged = dict(new_payload)
    merged_components = {}

    def ts_sort_value(value):
        try:
            return float(value)
        except (TypeError, ValueError):
            dt = pd.to_datetime(
                value,
                utc=True,
                errors="coerce",
            )

            if pd.isna(dt):
                return float("-inf")

            return dt.timestamp()

    for axis in ("Z", "N", "E"):
        points = {}

        for comp in (
            old_comps.get(axis, {}),
            new_comps.get(axis, {}),
        ):
            if not isinstance(comp, dict):
                continue

            vals = comp.get("data") or []
            times = comp.get("timestamps") or []

            for timestamp, value in zip(times, vals):
                points[str(timestamp)] = (timestamp, value)

        ordered = sorted(
            points.values(),
            key=lambda item: ts_sort_value(item[0]),
        )

        if ordered:
            latest = ts_sort_value(ordered[-1][0])
            cutoff = latest - keep_seconds

            ordered = [
                item
                for item in ordered
                if ts_sort_value(item[0]) >= cutoff
            ]

        template = (
            new_comps.get(axis)
            if isinstance(new_comps.get(axis), dict)
            else old_comps.get(axis, {})
        )

        merged_components[axis] = {
            **(
                template
                if isinstance(template, dict)
                else {}
            ),
            "timestamps": [
                item[0] for item in ordered
            ],
            "data": [
                item[1] for item in ordered
            ],
        }

    merged["components"] = merged_components

    merged.setdefault(
        "station",
        new_payload.get("station")
        or old_payload.get("station"),
    )

    merged.setdefault(
        "sampling_rate",
        new_payload.get("sampling_rate")
        or old_payload.get("sampling_rate")
        or 20.0,
    )

    return merged
