
import time
import json
import uuid
from datetime import datetime, timedelta, timezone

import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st

from eew_cache import (
    get_redis,
    read_snapshot,
    read_snapshots,
    write_snapshot,
    is_running,
    acquire_leader,
    renew_leader,
    release_leader,
    stop_globally,
    merge_waveform_snapshots,
    RUNNING_KEY,
    LOCK_KEY,
)
from plotly.subplots import make_subplots


# ============================================================
# Page configuration
# ============================================================

st.set_page_config(
    page_title="EEW 即時地震監控",
    page_icon="🌏",
    layout="wide",
)

st.title("🌏 EEW 即時地震監控")
st.caption("即時地震波形、測站資料延遲、AI 推論與事件上傳狀態")

API_URL = st.secrets.get("EEW_API_URL", "").rstrip("/")
API_TOKEN = st.secrets.get("EEW_API_TOKEN", "")
ADMIN_EMAIL = st.secrets.get("ADMIN_EMAIL", "").strip().lower()

TAIPEI_TZ = timezone(timedelta(hours=8))
WAVEFORM_SECONDS = 200
WAVEFORM_REFRESH_SECONDS = 3

HEADERS = {}
if API_TOKEN:
    HEADERS["Authorization"] = f"Bearer {API_TOKEN}"


# ============================================================
# API and shared-cache clients
# ============================================================

def api_fetch(path, params=None, timeout=12):
    """只有 Leader 可以呼叫 Azure FastAPI。"""
    if not API_URL:
        return None, "尚未設定 EEW_API_URL", None

    if not API_TOKEN:
        return None, "尚未設定 EEW_API_TOKEN", None

    url = f"{API_URL}/{path.lstrip('/')}"
    start = time.perf_counter()

    try:
        response = requests.get(
            url,
            headers=HEADERS,
            params=params,
            timeout=timeout,
        )

        elapsed_ms = (time.perf_counter() - start) * 1000

        response.raise_for_status()

        return response.json(), None, elapsed_ms

    except requests.exceptions.Timeout:
        return None, "API 連線逾時", (
            time.perf_counter() - start
        ) * 1000

    except requests.exceptions.ConnectionError:
        return None, "無法連線至 API", (
            time.perf_counter() - start
        ) * 1000

    except requests.exceptions.HTTPError as exc:
        elapsed_ms = (
            time.perf_counter() - start
        ) * 1000

        code = (
            exc.response.status_code
            if exc.response is not None
            else "未知"
        )

        if code in (401, 403):
            return None, "API Token 驗證失敗", elapsed_ms

        return None, f"API HTTP 錯誤：{code}", elapsed_ms

    except (
        ValueError,
        requests.exceptions.RequestException,
    ) as exc:
        return None, f"API 回應錯誤：{exc}", (
            time.perf_counter() - start
        ) * 1000


def api_get(path, params=None, timeout=12):
    """Viewer 只讀 Redis，不直接呼叫 Azure API。"""
    try:
        return read_snapshot(path)

    except Exception as exc:
        return None, f"Redis 快取讀取失敗：{exc}", None


def _fetch_and_cache(
    path,
    params=None,
    key=None,
    timeout=12,
    ensure_leader=None,
):
    """Leader 從 Azure 取得資料，確認 Lock 後才寫入 Redis。"""

    data, error, elapsed = api_fetch(
        path,
        params=params,
        timeout=timeout,
    )

    if data is None:
        return data, error, elapsed

    # API 回應後重新確認 Leader。
    if ensure_leader is not None:
        if not ensure_leader():
            return None, "Leader 已停止，取消快取寫入", elapsed

    if key:
        write_snapshot(
            key,
            data,
            elapsed_ms=elapsed,
        )

    return data, None, elapsed


def _update_waveform(station_id, ensure_leader):
    """取得最近波形並合併成 200 秒資料。"""

    if not ensure_leader():
        return

    key = f"eew:snapshot:waveform:{station_id}"

    r = get_redis()

    raw = r.get(key)
    old = None

    if raw:
        try:
            old = json.loads(raw).get("data")
        except (ValueError, TypeError):
            old = None

    # 初次取得 180 秒，後續取得最近 60 秒。
    seconds = 60 if old else 180

    data, error, elapsed = api_fetch(
        f"/api/v1/waveforms/{station_id}",
        params={"seconds": seconds},
        timeout=15,
    )

    if data is None:
        return

    # API 請求完成後再次確認 Leader。
    if not ensure_leader():
        return

    merged = merge_waveform_snapshots(
        old,
        data,
        keep_seconds=WAVEFORM_SECONDS,
    )

    # 寫入前最後確認 Leader。
    if not ensure_leader():
        return

    write_snapshot(
        key,
        merged,
        elapsed_ms=elapsed,
    )


# ============================================================
# Leader updater
# ============================================================

@st.fragment(run_every=3)
def leader_updater():

    owner = st.session_state.get("eew_leader_owner")

    if not owner:
        return

    def ensure_leader():

        # 確認 Lock 是否仍屬於目前 Session。
        if get_redis().get(LOCK_KEY) != owner:
            st.session_state.pop(
                "eew_leader_owner",
                None,
            )
            return False

        now = time.time()

        last_renew = st.session_state.get(
            "eew_last_leader_renew",
            0,
        )

        # 每 5 秒續租一次。
        if now - last_renew >= 5:

            if not renew_leader(owner):
                st.session_state.pop(
                    "eew_leader_owner",
                    None,
                )
                return False

            st.session_state[
                "eew_last_leader_renew"
            ] = now

        return True

    try:

        if not ensure_leader():
            return

        now = time.time()

        # ----------------------------------------------------
        # 系統狀態：每 15 秒更新
        # ----------------------------------------------------

        if (
            now - st.session_state.get(
                "eew_last_status_poll",
                0,
            ) >= 15
        ):

            status_results = []

            for endpoint, cache_key in (
                (
                    "/health",
                    "eew:snapshot:health",
                ),
                (
                    "/api/v1/stations",
                    "eew:snapshot:stations",
                ),
                (
                    "/api/v1/metrics",
                    "eew:snapshot:metrics",
                ),
            ):

                if not ensure_leader():
                    return

                result = _fetch_and_cache(
                    endpoint,
                    key=cache_key,
                    ensure_leader=ensure_leader,
                )

                status_results.append(result)

            stations = status_results[1][0]

            if stations is not None:
                st.session_state[
                    "eew_cached_station_ids"
                ] = get_station_ids(stations)

            st.session_state[
                "eew_last_status_poll"
            ] = now

        # ----------------------------------------------------
        # 上傳狀態：每 30 秒更新
        # ----------------------------------------------------

        if (
            now - st.session_state.get(
                "eew_last_upload_poll",
                0,
            ) >= 30
        ):

            if not ensure_leader():
                return

            _fetch_and_cache(
                "/api/v1/upload-status",
                key="eew:snapshot:upload-status",
                ensure_leader=ensure_leader,
            )

            st.session_state[
                "eew_last_upload_poll"
            ] = now

        # ----------------------------------------------------
        # 波形：每次 Leader Fragment 執行時更新
        # ----------------------------------------------------

        station_ids = st.session_state.get(
            "eew_cached_station_ids",
            [],
        )

        for station_id in station_ids:

            if not ensure_leader():
                return

            _update_waveform(
                station_id,
                ensure_leader,
            )

    except Exception as exc:
        st.session_state[
            "eew_leader_error"
        ] = str(exc)


# ============================================================
# Time formatting
# ============================================================

def parse_datetime(value):
    """解析 ISO 8601 或 Unix timestamp。"""

    if value is None:
        return None

    try:

        if isinstance(value, (int, float)):
            return datetime.fromtimestamp(
                float(value),
                tz=timezone.utc,
            )

        dt = pd.to_datetime(
            value,
            utc=True,
            errors="coerce",
        )

        if pd.isna(dt):
            return None

        return dt.to_pydatetime()

    except (
        ValueError,
        TypeError,
        OverflowError,
    ):
        return None


def format_taipei_time(value):
    """將時間轉成台灣時間 UTC+8。"""

    dt = parse_datetime(value)

    if dt is None:
        return "—"

    return dt.astimezone(
        TAIPEI_TZ
    ).strftime("%Y-%m-%d %H:%M:%S")


def format_duration_ms(value):

    if value is None:
        return "—"

    try:
        value = float(value)

    except (ValueError, TypeError):
        return "—"

    if value < 1000:
        return f"{value:.1f} ms"

    return f"{value / 1000:.2f} 秒"


def format_packet_age(value):
    """計算最後封包距離現在多久。"""

    dt = parse_datetime(value)

    if dt is None:
        return "—"

    elapsed = (
        datetime.now(timezone.utc)
        - dt.astimezone(timezone.utc)
    ).total_seconds()

    if elapsed < -1:
        return f"時間差異 {abs(elapsed):.1f} 秒"

    elapsed = max(0, elapsed)

    if elapsed < 60:
        return f"{elapsed:.1f} 秒"

    if elapsed < 3600:
        return f"{elapsed / 60:.1f} 分鐘"

    return f"{elapsed / 3600:.1f} 小時"


# ============================================================
# Data structure helpers
# ============================================================

def get_station_ids(data):
    """從 stations API 取得測站清單。"""

    if not isinstance(data, dict):
        return []

    stations = data.get("stations", data)

    if isinstance(stations, dict):

        excluded = {
            "status",
            "api_timestamp",
            "message",
            "count",
        }

        return [
            key
            for key, value in stations.items()
            if key not in excluded
            and isinstance(value, (dict, bool, str))
        ]

    if isinstance(stations, list):

        result = []

        for item in stations:

            if isinstance(item, dict):

                sid = (
                    item.get("station")
                    or item.get("station_id")
                    or item.get("id")
                )

                if sid:
                    result.append(sid)

            elif isinstance(item, str):
                result.append(item)

        return result

    return []


def get_metrics_stations(data):
    """取得 Metrics 中的測站字典。"""

    if not isinstance(data, dict):
        return {}

    stations = data.get(
        "stations",
        data.get("station_metrics", data),
    )

    if isinstance(stations, dict):

        return {
            key: value
            for key, value in stations.items()
            if isinstance(value, dict)
            and (
                "data_latency_ms" in value
                or "last_packet_received_at" in value
                or "buffer_valid" in value
                or "inference" in value
            )
        }

    if isinstance(stations, list):

        result = {}

        for item in stations:

            if not isinstance(item, dict):
                continue

            sid = (
                item.get("station")
                or item.get("station_id")
                or item.get("id")
            )

            if sid:
                result[sid] = item

        return result

    return {}


# ============================================================
# Upload status helpers
# ============================================================

def get_upload_statuses(data):

    if not isinstance(data, dict):
        return {}

    statuses = data.get("statuses", data)

    if not isinstance(statuses, dict):
        return {}

    return statuses


def translate_upload_status(status):
    """將 API 狀態轉成使用者看得懂的文字。"""

    status = str(status or "").upper()

    if status == "SUCCESS":
        return "成功", "success"

    if status in ("FAILED", "ERROR"):
        return "失敗", "error"

    retry_states = {
        "RETRY",
        "RETRYING",
        "RETRY_WAIT",
        "PENDING",
        "QUEUED",
        "PROCESSING",
        "IN_PROGRESS",
        "RUNNING",
        "WAITING",
    }

    if status in retry_states or "RETRY" in status:
        return "重試中", "warning"

    if status:
        return status, "info"

    return "尚無紀錄", "info"


# ============================================================
# Waveform data helpers
# ============================================================

def normalize_waveform_payload(waveform_data):
    """相容不同 API 包裝方式，統一取得 Z/N/E 元件資料。"""

    if not isinstance(waveform_data, dict):
        return {}, {}

    payload = waveform_data.get(
        "data",
        waveform_data,
    )

    if not isinstance(payload, dict):
        payload = waveform_data

    components = payload.get("components")

    if not isinstance(components, dict):

        components = {
            axis: payload.get(axis)
            for axis in ("Z", "N", "E")
            if isinstance(payload.get(axis), dict)
        }

    if not isinstance(components, dict):
        components = {}

    buffer_status = payload.get(
        "buffer_status",
        waveform_data.get("buffer_status", {}),
    )

    if not isinstance(buffer_status, dict):
        buffer_status = {}

    return components, buffer_status


def waveform_component_frame(component_data):
    """將單一分量的資料與時間戳整理成 DataFrame。"""

    if not isinstance(component_data, dict):
        return pd.DataFrame(
            columns=["time", "value"]
        )

    values = component_data.get("data", [])
    timestamps = component_data.get("timestamps", [])

    if values is None or timestamps is None:
        return pd.DataFrame(
            columns=["time", "value"]
        )

    try:

        if len(values) == 0 or len(timestamps) == 0:
            return pd.DataFrame(
                columns=["time", "value"]
            )

        if len(values) != len(timestamps):
            return pd.DataFrame(
                columns=["time", "value"]
            )

    except TypeError:

        return pd.DataFrame(
            columns=["time", "value"]
        )

    value_series = pd.to_numeric(
        pd.Series(values),
        errors="coerce",
    )

    timestamp_series = pd.Series(timestamps)

    numeric_timestamps = pd.to_numeric(
        timestamp_series,
        errors="coerce",
    )

    if numeric_timestamps.notna().any():

        times = pd.to_datetime(
            numeric_timestamps,
            unit="s",
            utc=True,
            errors="coerce",
        )

    else:

        times = pd.to_datetime(
            timestamp_series,
            utc=True,
            errors="coerce",
        )

    df = pd.DataFrame({
        "time": times,
        "value": value_series,
    }).dropna()

    if df.empty:
        return df

    df["time"] = (
        df["time"]
        .dt.tz_convert("Asia/Taipei")
        .dt.tz_localize(None)
    )

    return df


# ============================================================
# Plotly waveform
# ============================================================

def create_waveform_figure(waveform_data):
    """建立白底、完整座標網格的 Z/N/E 即時波形。"""

    components, _ = normalize_waveform_payload(
        waveform_data
    )

    payload = waveform_data.get(
        "data",
        waveform_data,
    )

    if not isinstance(payload, dict):
        payload = waveform_data

    sampling_rate = float(
        payload.get("sampling_rate") or 20.0
    )

    fig = make_subplots(
        rows=3,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.065,
        subplot_titles=(
            "Z - Vertical",
            "N - North / South",
            "E - East / West",
        ),
    )

    component_names = ["Z", "N", "E"]
    all_times = []

    for row, component in enumerate(
        component_names,
        start=1,
    ):

        df = waveform_component_frame(
            components.get(component)
        )

        if df.empty:
            continue

        max_samples = max(
            1,
            int(
                WAVEFORM_SECONDS
                * sampling_rate
            ),
        )

        df = df.tail(max_samples)

        if df.empty:
            continue

        all_times.extend(
            df["time"].tolist()
        )

        fig.add_trace(
            go.Scatter(
                x=df["time"],
                y=df["value"],
                mode="lines",
                name=component,
                line={
                    "color": "#2563EB",
                    "width": 1.15,
                },
                hovertemplate=(
                    "%{x|%Y-%m-%d %H:%M:%S.%L}"
                    "<br>振幅：%{y:.3f}"
                    "<extra>" + component + "</extra>"
                ),
                connectgaps=False,
            ),
            row=row,
            col=1,
        )

    if all_times:

        latest_time = max(all_times)

        earliest_time = (
            latest_time
            - timedelta(seconds=WAVEFORM_SECONDS)
        )

        fig.update_xaxes(
            range=[
                earliest_time,
                latest_time,
            ],
            type="date",
            tickformat="%H:%M:%S",
            dtick=20_000,
            ticks="outside",
            ticklabelmode="period",
            showticklabels=True,
            showgrid=True,
            gridcolor="#D8DEE8",
            gridwidth=1,
            minor={
                "dtick": 5_000,
                "showgrid": True,
                "gridcolor": "#EEF2F7",
                "gridwidth": 0.6,
            },
            showline=True,
            linecolor="#94A3B8",
            linewidth=1,
            zeroline=False,
        )

    fig.update_yaxes(
        title_text="振幅",
        showticklabels=True,
        ticks="outside",
        showgrid=True,
        gridcolor="#D8DEE8",
        gridwidth=1,
        minor={
            "showgrid": True,
            "gridcolor": "#EEF2F7",
            "gridwidth": 0.6,
        },
        showline=True,
        linecolor="#94A3B8",
        linewidth=1,
        zeroline=True,
        zerolinecolor="#94A3B8",
        zerolinewidth=1,
        automargin=True,
    )

    fig.update_layout(
        height=780,
        margin={
            "l": 75,
            "r": 25,
            "t": 75,
            "b": 65,
        },
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font={
            "color": "#1F2937",
            "size": 12,
        },
        showlegend=False,
        hovermode="x unified",
        uirevision="eew-live-waveform",
    )

    fig.update_annotations(
        font={
            "color": "#334155",
            "size": 13,
        }
    )

    fig.update_xaxes(
        title_text="波形時間（台灣時間 UTC+8）",
        row=3,
        title_standoff=12,
    )

    return fig


# ============================================================
# Authentication, Redis configuration, and global controls
# ============================================================

try:

    redis_client = get_redis()

except Exception as exc:

    st.error(
        f"Redis 尚未設定或連線失敗：{exc}"
    )

    st.info(
        "請在 Streamlit Secrets 設定 REDIS_URL，"
        "並確認 requirements.txt 已加入 redis 套件。"
    )

    st.stop()


try:

    logged_in = bool(
        st.user.is_logged_in
    )

    logged_in_email = (
        str(st.user.email or "").strip().lower()
        if logged_in
        else ""
    )

    email_verified = (
        bool(st.user.email_verified)
        if logged_in
        else False
    )

except Exception:

    logged_in = False
    logged_in_email = ""
    email_verified = False


is_admin = bool(
    ADMIN_EMAIL
    and logged_in
    and email_verified
    and logged_in_email == ADMIN_EMAIL
)


with st.container(border=True):

    st.markdown("**資料更新控制**")

    try:

        running_now = is_running()
        lock_owner = redis_client.get(LOCK_KEY)

    except Exception:

        running_now = False
        lock_owner = None

    if is_admin:

        st.success(
            f"管理者已驗證：{logged_in_email}"
        )

        col_start, col_stop, col_logout = st.columns(3)

        with col_start:

            if st.button(
                "啟動資料更新",
                type="primary",
                use_container_width=True,
            ):

                if not API_URL or not API_TOKEN:

                    st.error(
                        "管理者端缺少 EEW_API_URL 或 EEW_API_TOKEN。"
                    )

                else:

                    owner = (
                        st.session_state.get(
                            "eew_leader_owner"
                        )
                        or str(uuid.uuid4())
                    )

                    if acquire_leader(owner):

                        st.session_state[
                            "eew_leader_owner"
                        ] = owner

                        st.session_state.pop(
                            "eew_leader_error",
                            None,
                        )

                        st.session_state[
                            "eew_last_leader_renew"
                        ] = time.time()

                        st.session_state[
                            "eew_last_status_poll"
                        ] = 0

                        st.session_state[
                            "eew_last_upload_poll"
                        ] = 0

                        st.rerun()

                    else:

                        st.warning(
                            "目前已有其他管理者 Session "
                            "持有 Leader Lock；請勿重複啟動。"
                        )

        with col_stop:

            if st.button(
                "全域停止更新",
                use_container_width=True,
            ):

                stop_globally(
                    st.session_state.get(
                        "eew_leader_owner"
                    )
                )

                st.session_state.pop(
                    "eew_leader_owner",
                    None,
                )

                st.session_state.pop(
                    "eew_last_leader_renew",
                    None,
                )

                st.success(
                    "已送出全域停止指令；"
                    "所有使用者將停止取得新資料。"
                )

                st.rerun()

        with col_logout:

            if st.button(
                "管理者登出",
                use_container_width=True,
            ):

                st.logout()

        if st.session_state.get(
            "eew_leader_owner"
        ):

            st.caption(
                "目前此管理者 Session 持有 Leader Lock，"
                "正在集中更新資料。"
            )

        elif running_now and lock_owner:

            st.info(
                "資料更新已啟動；"
                "Leader Lock 由另一個管理者 Session 持有。"
            )

        elif running_now:

            st.warning(
                "更新旗標仍開啟，但目前沒有有效 Leader Lock；"
                "請重新啟動更新。"
            )

        else:

            st.info(
                "目前資料更新已停止。"
                "Redis 保留最後一份快取資料。"
            )

        if st.session_state.get(
            "eew_leader_error"
        ):

            st.error(
                "Leader 更新錯誤："
                + st.session_state["eew_leader_error"]
            )

    elif logged_in:

        st.warning(
            "目前登入帳號沒有管理者權限；"
            "儀表板維持唯讀。"
        )

        if st.button("登出"):
            st.logout()

    else:

        st.caption(
            "觀眾可直接唯讀觀看；"
            "管理者請使用指定 Google 帳號登入。"
        )

        if st.button("管理者 Google 登入"):
            st.login()

    if not running_now:

        st.info(
            "系統目前未更新資料；"
            "畫面若有舊資料，將維持最後一次快取內容。"
        )

    else:

        st.caption(
            "資料更新中：觀眾端只讀取 Redis，"
            "不會直接呼叫 Azure FastAPI。"
        )


if (
    is_admin
    and st.session_state.get("eew_leader_owner")
):
    leader_updater()


# ============================================================
# Section 1: System status and latency
# Refresh every 15 seconds
# ============================================================

@st.fragment(run_every=15)
def system_monitor():

    st.subheader("一、系統與測站狀態")

    if not is_running():

        st.warning(
            "資料更新已停止，目前顯示 Redis "
            "保留的最後一份快取資料。"
        )

    (
        (
            health,
            health_error,
            health_ms,
        ),
        (
            stations_data,
            stations_error,
            stations_ms,
        ),
        (
            metrics_data,
            metrics_error,
            metrics_ms,
        ),
    ) = read_snapshots((
        "/health",
        "/api/v1/stations",
        "/api/v1/metrics",
    ))

    if health_error:

        st.error(
            f"API 健康檢查失敗：{health_error}"
        )

    elif isinstance(health, dict):

        cols = st.columns(4)

        cols[0].metric(
            "API 狀態",
            health.get("status", "未知"),
        )

        cols[1].metric(
            "SeedLink",
            "正常"
            if health.get("seedlink_connected")
            else "異常",
        )

        cols[2].metric(
            "測站總數",
            health.get("stations_count", "—"),
        )

        cols[3].metric(
            "有效測站",
            health.get("stations_valid", "—"),
        )

    station_ids = get_station_ids(
        stations_data
    )

    metrics_stations = get_metrics_stations(
        metrics_data
    )

    if not station_ids:
        station_ids = list(
            metrics_stations.keys()
        )

    st.session_state[
        "eew_station_ids"
    ] = station_ids

    if stations_error:

        st.warning(
            f"測站清單取得失敗：{stations_error}"
        )

    if metrics_error:

        st.warning(
            f"Metrics 取得失敗：{metrics_error}"
        )

    if station_ids:

        st.markdown("#### 各測站資料延遲")

        latency_rows = []

        for station_id in station_ids:

            metric = metrics_stations.get(
                station_id,
                {},
            )

            packet_times = metric.get(
                "last_packet_received_at",
                {},
            )

            if not isinstance(packet_times, dict):
                packet_times = {}

            inference = metric.get(
                "inference",
                {},
            )

            if not isinstance(inference, dict):
                inference = {}

            latency_rows.append({

                "測站": station_id,

                "Buffer 有效": (
                    "是"
                    if metric.get("buffer_valid") is True
                    else "否"
                    if metric.get("buffer_valid") is False
                    else "—"
                ),

                "Buffer 已滿": (
                    "是"
                    if metric.get("buffer_full") is True
                    else "否"
                    if metric.get("buffer_full") is False
                    else "—"
                ),

                "資料延遲": format_duration_ms(
                    metric.get("data_latency_ms")
                ),

                "Z 封包延遲": format_packet_age(
                    packet_times.get("Z")
                ),

                "N 封包延遲": format_packet_age(
                    packet_times.get("N")
                ),

                "E 封包延遲": format_packet_age(
                    packet_times.get("E")
                ),

                "AI 推論延遲": format_duration_ms(
                    inference.get(
                        "last_inference_latency_ms"
                    )
                ),

                "最新樣本時間（UTC+8）": format_taipei_time(
                    metric.get(
                        "latest_sample_timestamp"
                    )
                ),

            })

        st.dataframe(
            pd.DataFrame(latency_rows),
            use_container_width=True,
            hide_index=True,
        )

        st.caption(
            "資料延遲、封包延遲與 AI 推論延遲為不同指標，"
            "分別依 API 原始欄位呈現。"
        )

    else:

        st.info(
            "目前沒有可用的測站資料。"
        )

    st.markdown("#### API 回應時間")

    api_rows = [
        {
            "API": "/health",
            "回應時間": format_duration_ms(
                health_ms
            ),
        },
        {
            "API": "/api/v1/stations",
            "回應時間": format_duration_ms(
                stations_ms
            ),
        },
        {
            "API": "/api/v1/metrics",
            "回應時間": format_duration_ms(
                metrics_ms
            ),
        },
    ]

    st.dataframe(
        pd.DataFrame(api_rows),
        use_container_width=True,
        hide_index=True,
    )

    st.caption(
        "API 回應時間由 Streamlit 端量測，"
        "不會修改 FastAPI 的時間或系統設定。"
    )

    # --------------------------------------------------------
    # AI inference statistics
    # --------------------------------------------------------

    st.divider()

    st.subheader("二、AI 推論統計")

    totals = {
        "submitted": 0,
        "replaced": 0,
        "completed": 0,
        "errors": 0,
    }

    for metric in metrics_stations.values():

        inference = metric.get(
            "inference",
            {},
        )

        if not isinstance(inference, dict):
            continue

        for key in totals:

            try:

                totals[key] += int(
                    inference.get(key, 0) or 0
                )

            except (ValueError, TypeError):
                pass

    cols = st.columns(4)

    cols[0].metric(
        "已提交",
        totals["submitted"],
    )

    cols[1].metric(
        "已取代",
        totals["replaced"],
    )

    cols[2].metric(
        "已完成",
        totals["completed"],
    )

    cols[3].metric(
        "錯誤數",
        totals["errors"],
    )

    if metrics_stations:

        inference_rows = []

        for station_id, metric in metrics_stations.items():

            inference = metric.get(
                "inference",
                {},
            )

            if not isinstance(inference, dict):
                continue

            inference_rows.append({

                "測站": station_id,

                "最近推論延遲": format_duration_ms(
                    inference.get(
                        "last_inference_latency_ms"
                    )
                ),

                "最後推論開始時間（UTC+8）": format_taipei_time(
                    inference.get(
                        "last_inference_started_at"
                    )
                ),

                "最後推論完成時間（UTC+8）": format_taipei_time(
                    inference.get(
                        "last_inference_completed_at"
                    )
                ),

            })

        if inference_rows:

            st.dataframe(
                pd.DataFrame(inference_rows),
                use_container_width=True,
                hide_index=True,
            )


# ============================================================
# Section 2: Live scrolling waveform
# Refresh every 3 seconds
# ============================================================

@st.fragment(run_every=WAVEFORM_REFRESH_SECONDS)
def live_waveform():

    st.divider()

    st.subheader(
        "三、即時地震波形監看"
    )

    if not is_running():

        st.caption(
            "資料更新已停止；"
            "以下波形為最後一次快取內容。"
        )

    station_ids = st.session_state.get(
        "eew_station_ids",
        [],
    )

    if not station_ids:

        st.info(
            "正在等待測站清單..."
        )

        return

    selected_station = st.selectbox(
        "選擇測站",
        station_ids,
        key="live_waveform_station",
    )

    waveform_data, waveform_error, waveform_ms = api_get(
        f"/api/v1/waveforms/{selected_station}",
        params={
            "seconds": WAVEFORM_SECONDS,
        },
        timeout=15,
    )

    if waveform_error:

        st.warning(
            f"波形資料取得失敗：{waveform_error}"
        )

        return

    if not isinstance(waveform_data, dict):

        st.warning(
            "API 沒有回傳有效波形資料。"
        )

        return

    components, _buffer_status = normalize_waveform_payload(
        waveform_data
    )

    if not components:

        st.warning(
            "API 回傳成功，但找不到 Z/N/E 波形資料；"
            "請確認波形 API 的回傳欄位。"
        )

        return

    payload = waveform_data.get(
        "data",
        waveform_data,
    )

    if not isinstance(payload, dict):
        payload = waveform_data

    sampling_rate = payload.get(
        "sampling_rate",
        20.0,
    )

    fig = create_waveform_figure(
        waveform_data
    )

    st.plotly_chart(
        fig,
        use_container_width=True,
        config={
            "displayModeBar": False,
            "scrollZoom": False,
            "responsive": True,
        },
        key="eew_live_waveform",
    )

    counts = {}

    for component in ["Z", "N", "E"]:

        item = components.get(
            component,
            {},
        )

        values = (
            item.get("data", [])
            if isinstance(item, dict)
            else []
        )

        try:

            counts[component] = (
                len(values)
                if values is not None
                else 0
            )

        except TypeError:

            counts[component] = 0

    cols = st.columns(4)

    cols[0].metric(
        "取樣率",
        f"{sampling_rate} Hz",
    )

    cols[1].metric(
        "Z 原始筆數",
        counts["Z"],
    )

    cols[2].metric(
        "N 原始筆數",
        counts["N"],
    )

    cols[3].metric(
        "E 原始筆數",
        counts["E"],
    )

    st.caption(
        f"目前顯示最近 {WAVEFORM_SECONDS} 秒波形｜"
        f"每 {WAVEFORM_REFRESH_SECONDS} 秒更新｜"
        f"API 回應時間：{format_duration_ms(waveform_ms)}"
    )

    st.caption(
        "時間軸使用波形資料本身的 timestamps，"
        "並在 Streamlit 轉換為台灣時間 UTC+8。"
    )


# ============================================================
# Section 3: Upload status
# Refresh every 30 seconds
# ============================================================

@st.fragment(run_every=30)
def upload_monitor():

    st.divider()

    st.subheader(
        "四、事件上傳與每日同步狀態"
    )

    if not is_running():

        st.caption(
            "資料更新已停止；"
            "以下狀態為最後一次快取內容。"
        )

    upload_data, upload_error, _ = api_get(
        "/api/v1/upload-status"
    )

    if upload_error:

        st.warning(
            f"上傳狀態取得失敗：{upload_error}"
        )

        return

    statuses = get_upload_statuses(
        upload_data
    )

    if not statuses:

        st.info(
            "目前沒有上傳任務狀態。"
        )

        return

    task_names = [
        (
            "realtime_event",
            "即時事件上傳",
        ),
        (
            "daily_sync",
            "每日同步",
        ),
    ]

    cols = st.columns(2)

    for index, (
        task_key,
        display_name,
    ) in enumerate(task_names):

        task_info = statuses.get(
            task_key
        )

        with cols[index]:

            with st.container(border=True):

                st.markdown(
                    f"**{display_name}**"
                )

                if task_info is None:

                    st.info(
                        "尚無任務紀錄"
                    )

                    continue

                if not isinstance(task_info, dict):

                    st.info(
                        "目前沒有可讀取的任務資訊"
                    )

                    continue

                raw_status = task_info.get(
                    "status"
                )

                (
                    display_status,
                    status_type,
                ) = translate_upload_status(
                    raw_status
                )

                if status_type == "success":

                    st.success(
                        display_status
                    )

                elif status_type == "error":

                    st.error(
                        display_status
                    )

                elif status_type == "warning":

                    st.warning(
                        display_status
                    )

                else:

                    st.info(
                        display_status
                    )

                updated_at = task_info.get(
                    "updated_at"
                )

                st.markdown(
                    "**上次更新時間**"
                )

                st.write(
                    format_taipei_time(updated_at)
                    + "（UTC+8）"
                )

    st.caption(
        "狀態與時間直接使用 API 回傳的任務紀錄。"
        "SUCCESS 代表該任務回報成功，"
        "不代表所有類型的事件資料都已存在 Dataset。"
    )


# ============================================================
# Main layout
# ============================================================

system_monitor()

live_waveform()

upload_monitor()

st.divider()

st.caption(
    "EEW Live Monitoring｜"
    "資料由 Redis 共用快取提供，"
    "顯示時間統一使用台灣時間 UTC+8。"
)
