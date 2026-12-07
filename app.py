import time
from datetime import datetime, timedelta, timezone

import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st
from plotly.subplots import make_subplots


# ============================================================
# Page configuration
# ============================================================

st.set_page_config(
    page_title="EEW 即時地震監控",
    page_icon="🌏",
    layout="wide",
)

# 手機窄螢幕：縮小頁面左右留白，讓波形圖盡量使用完整螢幕寬度。
# 不改變 st.columns 的排列方式（Streamlit 在窄螢幕本身會自動上下堆疊）。
st.markdown(
    """
    <style>
    @media (max-width: 640px) {
        .block-container,
        [data-testid="stMainBlockContainer"] {
            padding-left: 0.6rem !important;
            padding-right: 0.6rem !important;
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("🌏 EEW 即時地震監控")
st.caption("即時地震波形、測站資料延遲、AI 推論與事件上傳狀態")

API_URL = st.secrets.get("EEW_API_URL", "").rstrip("/")
API_TOKEN = st.secrets.get("EEW_API_TOKEN", "")

TAIPEI_TZ = timezone(timedelta(hours=8))

# 前端顯示最近 200 秒（電腦版；同時也是前端累積資料的保留秒數）
WAVEFORM_SECONDS = 200

# 手機版僅在圖表上顯示最近 100 秒，避免窄螢幕上波形過度擁擠。
# 只影響圖表顯示範圍，不影響前端累積、API 請求或後端 Buffer。
# 同時也是手機版縮放 slider 的最大值與預設值。
MOBILE_WAVEFORM_SECONDS = 100

# 手機版縮放 slider 的下限與步進（只影響圖表顯示範圍）。
# 下限 40 秒的設定理由：
#   - 手機繪圖區寬度約 250～300 px。以 20 Hz 計，40 秒 = 800 筆樣本，
#     約每 px 2.5～3 筆，線條仍連續平滑；若再縮短（例如 20 秒 = 400 筆，
#     每 px 約 1.4 筆）就會逼近「一個樣本一個像素」，只剩局部線段。
#   - 近場地震 P 波與 S 波相隔約 10～30 秒，40 秒仍足以在同一畫面看到
#     背景雜訊 → P 波 → S 波的完整變化趨勢。
#   - 上限 100 秒（約每 px 7 筆）已是手機版可辨識的最密程度，不再放寬。
# 40～100 秒、每 10 秒一格，共 7 個位置，每個位置都落在可辨識範圍內。
MOBILE_WAVEFORM_MIN_SECONDS = 40
MOBILE_WAVEFORM_STEP_SECONDS = 10
MOBILE_WAVEFORM_SLIDER_KEY = "mobile_waveform_display_seconds"

# API 請求參數維持原本可用的 60 秒，避免 422
API_WAVEFORM_SECONDS = 60

WAVEFORM_REFRESH_SECONDS = 1

HEADERS = {}
if API_TOKEN:
    HEADERS["Authorization"] = f"Bearer {API_TOKEN}"


# ============================================================
# Device detection (mobile / desktop)
# ============================================================

def is_mobile_client():
    """
    依瀏覽器 User-Agent 判斷是否為手機。
    st.context 需要 Streamlit 1.37 以上；若不存在或讀取失敗，
    一律退回電腦版版面，不影響其他功能。
    平板（iPad、沒有 Mobile 字樣的 Android 平板）視為電腦版。
    """
    try:
        user_agent = (
            st.context.headers.get("User-Agent", "") or ""
        ).lower()
    except Exception:
        return False

    if "ipad" in user_agent:
        return False

    if "iphone" in user_agent or "ipod" in user_agent:
        return True

    if "android" in user_agent and "mobile" in user_agent:
        return True

    if "windows phone" in user_agent:
        return True

    return False


# ============================================================
# API client
# ============================================================

def api_get(path, params=None, timeout=12):
    """回傳 (JSON data, error message, response time ms)。"""

    if not API_URL:
        return None, "尚未設定 EEW_API_URL", None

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
        elapsed_ms = (time.perf_counter() - start) * 1000
        return None, "API 連線逾時", elapsed_ms

    except requests.exceptions.ConnectionError:
        elapsed_ms = (time.perf_counter() - start) * 1000
        return None, "無法連線至 API", elapsed_ms

    except requests.exceptions.HTTPError as exc:
        elapsed_ms = (time.perf_counter() - start) * 1000
        code = (
            exc.response.status_code
            if exc.response is not None
            else "未知"
        )

        if code in (401, 403):
            return None, "API Token 驗證失敗", elapsed_ms

        detail = ""
        if exc.response is not None:
            try:
                detail = exc.response.text[:500]
            except Exception:
                pass

        return None, f"API HTTP 錯誤：{code}｜{detail}", elapsed_ms

    except (ValueError, requests.exceptions.RequestException) as exc:
        elapsed_ms = (time.perf_counter() - start) * 1000
        return None, f"API 回應錯誤：{exc}", elapsed_ms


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

    except (ValueError, TypeError, OverflowError):
        return None


def format_taipei_time(value):
    """將時間轉成台灣時間 UTC+8。"""

    dt = parse_datetime(value)

    if dt is None:
        return "—"

    return dt.astimezone(TAIPEI_TZ).strftime(
        "%Y-%m-%d %H:%M:%S"
    )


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
        datetime.now(timezone.utc) - dt.astimezone(timezone.utc)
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
            key for key, value in stations.items()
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


def merge_waveform_history(station_id, waveform_data):
    """
    將 API 每次回傳的最新波形累積在 Streamlit session_state。
    不增加 API 索取秒數；以 timestamps 去重，僅保留最近 WAVEFORM_SECONDS 秒。
    """
    if not isinstance(waveform_data, dict):
        return waveform_data

    components = waveform_data.get("components", {})
    if not isinstance(components, dict):
        return waveform_data

    state_key = f"eew_waveform_history_{station_id}"
    history = st.session_state.get(state_key, {
        "components": {"Z": {"data": [], "timestamps": []},
                       "N": {"data": [], "timestamps": []},
                       "E": {"data": [], "timestamps": []}},
        "sampling_rate": waveform_data.get("sampling_rate", 20.0),
    })

    sampling_rate = waveform_data.get("sampling_rate") or history.get("sampling_rate") or 20.0

    for axis in ("Z", "N", "E"):
        incoming = components.get(axis, {})
        if not isinstance(incoming, dict):
            continue

        new_values = incoming.get("data", [])
        new_times = incoming.get("timestamps", [])
        if not isinstance(new_values, (list, tuple)) or not isinstance(new_times, (list, tuple)):
            continue
        if not new_values or not new_times:
            continue

        count = min(len(new_values), len(new_times))
        new_df = pd.DataFrame({
            "timestamp": pd.to_numeric(pd.Series(new_times[:count]), errors="coerce"),
            "value": pd.to_numeric(pd.Series(new_values[:count]), errors="coerce"),
        }).dropna()

        old = history["components"].get(axis, {})
        old_values = old.get("data", []) if isinstance(old, dict) else []
        old_times = old.get("timestamps", []) if isinstance(old, dict) else []
        old_count = min(len(old_values), len(old_times))

        old_df = pd.DataFrame({
            "timestamp": pd.to_numeric(pd.Series(old_times[:old_count]), errors="coerce"),
            "value": pd.to_numeric(pd.Series(old_values[:old_count]), errors="coerce"),
        }).dropna()

        combined = pd.concat([old_df, new_df], ignore_index=True)
        if not combined.empty:
            # 相同 timestamp 代表同一筆樣本，保留最新收到的值。
            combined = (
                combined.drop_duplicates(subset=["timestamp"], keep="last")
                .sort_values("timestamp")
            )
            latest_timestamp = combined["timestamp"].max()
            combined = combined[
                combined["timestamp"] >= latest_timestamp - WAVEFORM_SECONDS
            ]

        history["components"][axis] = {
            "timestamps": combined["timestamp"].tolist() if not combined.empty else [],
            "data": combined["value"].tolist() if not combined.empty else [],
        }

    history["sampling_rate"] = sampling_rate
    st.session_state[state_key] = history

    # 每次仍使用 API 最新回傳的 buffer_status 等即時狀態，
    # 只有 components 改用前端累積後的資料。
    merged_data = dict(waveform_data)
    merged_data["components"] = history["components"]
    merged_data["sampling_rate"] = sampling_rate
    return merged_data


def metric_display(value, default="—"):
    """將 API 值轉為 st.metric 可接受的文字或數字。"""
    if value is None:
        return default
    if isinstance(value, (dict, list, tuple)):
        return str(value)
    return value


# ============================================================
# Mobile waveform zoom helpers
# ============================================================

def clamp_mobile_seconds(value):
    """將手機版顯示秒數限制在 [MIN, MOBILE_WAVEFORM_SECONDS] 內。"""
    try:
        value = int(value)
    except (ValueError, TypeError):
        return MOBILE_WAVEFORM_SECONDS

    return max(
        MOBILE_WAVEFORM_MIN_SECONDS,
        min(MOBILE_WAVEFORM_SECONDS, value),
    )


def mobile_zoom_slider():
    """
    手機版專用的共用縮放 slider（Z/N/E 三張圖共用），回傳目前顯示秒數。

    狀態管理：
    - 以固定 key 存在 st.session_state；只有「尚未初始化或值不合法」時才寫入
      預設值 100 秒。之後每秒 fragment 重跑都不會重設。
    - 呼叫 st.slider 時不傳 value，避免「同時用 value 與 session_state
      指定預設值」造成的警告與重設。
    - key 與測站無關，因此切換測站不會重設使用者設定。
    - 此函式只在 live_waveform fragment 內呼叫，調整 slider 只會
      重跑該 fragment，圖表立即更新，也不會動到歷史波形資料。
    """
    key = MOBILE_WAVEFORM_SLIDER_KEY

    current = st.session_state.get(key)
    if (
        not isinstance(current, int)
        or current < MOBILE_WAVEFORM_MIN_SECONDS
        or current > MOBILE_WAVEFORM_SECONDS
    ):
        st.session_state[key] = MOBILE_WAVEFORM_SECONDS

    selected = st.slider(
        "波形顯示時間（秒）",
        min_value=MOBILE_WAVEFORM_MIN_SECONDS,
        max_value=MOBILE_WAVEFORM_SECONDS,
        step=MOBILE_WAVEFORM_STEP_SECONDS,
        format="%d 秒",
        key=key,
        help="數值越小，波形放大越多；Z、N、E 三張圖同步縮放。",
    )

    return clamp_mobile_seconds(selected)


# ============================================================
# Plotly waveform
# ============================================================

def create_waveform_figure(
    waveform_data,
    is_mobile=False,
    mobile_display_seconds=None,
):
    """建立白底藍線 Z/N/E 即時波形。

    is_mobile=False：電腦版，維持原本共用 X 軸的三列結構，
                     增加子圖間距與整體高度。
    is_mobile=True ：手機版，三軸上下獨立排列，每個子圖有自己的
                     X 軸與 Y 軸刻度。顯示秒數由 mobile_display_seconds
                     （手機 slider）決定，限制在
                     [MOBILE_WAVEFORM_MIN_SECONDS, MOBILE_WAVEFORM_SECONDS]；
                     未提供時使用 MOBILE_WAVEFORM_SECONDS。
                     每個子圖維持橫向長條比例（約 2 : 1）。
    """

    components = waveform_data.get("components", {})
    sampling_rate = float(
        waveform_data.get("sampling_rate") or 20.0
    )

    if is_mobile:
        display_seconds = clamp_mobile_seconds(
            mobile_display_seconds
            if mobile_display_seconds is not None
            else MOBILE_WAVEFORM_SECONDS
        )

        # 手機可用繪圖寬度約 250～300 px（扣除頁面留白與左右 margin）。
        # 每個子圖繪圖區高度 130 px → 長寬比約 2 : 1（窄機型約 1.7 : 1），
        # 維持橫向長條，不會變成接近正方形。
        # 子圖間隔 48 px，剛好容納下一張圖的標題與上一張圖的 X 軸刻度。
        subplot_px = 130
        gap_px = 48
        figure_margin = {"l": 46, "r": 12, "t": 30, "b": 48}
        plot_area_px = 3 * subplot_px + 2 * gap_px
        figure_height = (
            plot_area_px + figure_margin["t"] + figure_margin["b"]
        )
        # vertical_spacing 為「繪圖區高度」的比例。
        vertical_spacing = gap_px / plot_area_px
        tick_size = 10
        axis_title_size = 11
        subplot_title_size = 13

        # 依目前顯示秒數調整刻度，維持約 3～4 個時間標籤，避免擁擠。
        if display_seconds >= 80:
            x_dtick = 30000
            x_minor_dtick = 10000
        elif display_seconds >= 50:
            x_dtick = 20000
            x_minor_dtick = 10000
        else:
            x_dtick = 10000
            x_minor_dtick = 5000
    else:
        display_seconds = WAVEFORM_SECONDS
        vertical_spacing = 0.11
        figure_height = 820
        figure_margin = {"l": 55, "r": 20, "t": 65, "b": 45}
        tick_size = 12
        axis_title_size = 13
        subplot_title_size = 14
        x_dtick = 20000
        x_minor_dtick = 5000

    fig = make_subplots(
        rows=3,
        cols=1,
        # 手機版每個波形保留自己的 X 軸刻度；電腦版維持共用 X 軸。
        shared_xaxes=not is_mobile,
        vertical_spacing=vertical_spacing,
        subplot_titles=(
            "Z - Vertical",
            "N - North / South",
            "E - East / West",
        ),
    )

    component_names = ["Z", "N", "E"]
    colors = {
        "Z": "#2563EB",
        "N": "#2563EB",
        "E": "#2563EB",
    }

    all_times = []

    for row, component in enumerate(component_names, start=1):

        component_data = components.get(component, {})

        if not isinstance(component_data, dict):
            continue

        values = component_data.get("data", [])
        timestamps = component_data.get("timestamps", [])

        if not values or not timestamps:
            continue

        if len(values) != len(timestamps):
            continue

        try:
            df = pd.DataFrame({
                "timestamp": pd.to_numeric(
                    pd.Series(timestamps),
                    errors="coerce",
                ),
                "value": pd.to_numeric(
                    pd.Series(values),
                    errors="coerce",
                ),
            })

            df = df.dropna()

            # 前端顯示最近 200 秒；20 Hz 時最多 4000 筆。
            # 手機版僅取目前 slider 所選的最近 display_seconds 秒。
            max_samples = int(
                display_seconds * sampling_rate
            )

            df = df.tail(max_samples)

            if df.empty:
                continue

            # API timestamp 為 Unix 秒。
            # 轉換成台灣時間後，移除 timezone 資訊。
            df["time"] = (
                pd.to_datetime(
                    df["timestamp"],
                    unit="s",
                    utc=True,
                    errors="coerce",
                )
                .dt.tz_convert("Asia/Taipei")
                .dt.tz_localize(None)
            )

            df = df.dropna(subset=["time"])

            if df.empty:
                continue

            all_times.extend(df["time"].tolist())

            fig.add_trace(
                go.Scatter(
                    x=df["time"],
                    y=df["value"],
                    mode="lines",
                    name=component,
                    line={
                        "color": colors[component],
                        "width": 1.25,
                    },
                    hovertemplate=(
                        "%{x|%Y-%m-%d %H:%M:%S.%L}"
                        "<br>振幅：%{y}"
                        "<extra>" + component + "</extra>"
                    ),
                ),
                row=row,
                col=1,
            )

        except (ValueError, TypeError, OverflowError):
            continue

    if all_times:
        latest_time = max(all_times)
        earliest_time = latest_time - timedelta(
            seconds=display_seconds
        )

        fig.update_xaxes(
            range=[earliest_time, latest_time],
            type="date",
            tickformat="%H:%M:%S",
            dtick=x_dtick,
            ticks="outside",
            showticklabels=True,
            tickfont={"color": "#111827", "size": tick_size},
            title_font={"color": "#111827", "size": axis_title_size},
            showgrid=True,
            gridcolor="#D8DEE8",
            gridwidth=1,
            minor={
                "dtick": x_minor_dtick,
                "showgrid": True,
                "gridcolor": "#EEF2F7",
                "gridwidth": 0.6,
            },
            showline=True,
            linecolor="#94A3B8",
            zeroline=False,
        )

    fig.update_yaxes(
        title_text="振幅",
        title_font={"color": "#111827", "size": axis_title_size},
        tickfont={"color": "#111827", "size": tick_size},
        showticklabels=True,
        ticks="outside",
        automargin=True,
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
        zeroline=True,
        zerolinecolor="#94A3B8",
    )

    fig.update_layout(
        height=figure_height,
        margin=figure_margin,
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font={
            "color": "#111827",
            "size": 13,
        },
        showlegend=False,
        hovermode="closest" if is_mobile else "x unified",
        # 電腦版維持原值；手機版讓 uirevision 隨 slider 秒數變化，
        # 確保調整縮放後 Plotly 會採用新的 X 軸範圍。
        uirevision=(
            f"eew-live-waveform-m{display_seconds}"
            if is_mobile
            else "eew-live-waveform"
        ),
    )

    fig.update_annotations(
        font={
            "color": "#111827",
            "size": subplot_title_size,
        }
    )

    if is_mobile:
        # 手機版：三個子圖各自保留 X 軸刻度；僅最下方子圖顯示 X 軸標題，
        # 節省垂直空間。
        fig.update_xaxes(title_text="時間（UTC+8）", row=3)

        # 手機版由 Streamlit slider 控制時間範圍：
        # 關閉 pan / 框選縮放（dragmode=False）並鎖定軸範圍（fixedrange），
        # 避免觸控拖曳圖表與瀏覽器上下滑動互相干擾。
        fig.update_xaxes(fixedrange=True)
        fig.update_yaxes(fixedrange=True)
        fig.update_layout(dragmode=False)
    else:
        fig.update_xaxes(
            title_text="波形時間（台灣時間 UTC+8）",
            row=3,
        )

    return fig


# ============================================================
# Configuration validation
# ============================================================

if not API_URL:
    st.error("請先在 Streamlit Secrets 設定 EEW_API_URL。")
    st.stop()

if not API_TOKEN:
    st.error("請先在 Streamlit Secrets 設定 EEW_API_TOKEN。")
    st.stop()


# ============================================================
# Section 1: System status and latency
# Refresh every 5 seconds
# ============================================================

@st.fragment(run_every=5)
def system_monitor():

    st.subheader("一、系統與測站狀態")

    health, health_error, health_ms = api_get("/health")

    stations_data, stations_error, stations_ms = api_get(
        "/api/v1/stations"
    )

    metrics_data, metrics_error, metrics_ms = api_get(
        "/api/v1/metrics"
    )

    if health_error:
        st.error(f"API 健康檢查失敗：{health_error}")
    else:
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

    station_ids = get_station_ids(stations_data)

    metrics_stations = get_metrics_stations(metrics_data)

    if not station_ids:
        station_ids = list(metrics_stations.keys())

    st.session_state["eew_station_ids"] = station_ids

    if stations_error:
        st.warning(f"測站清單取得失敗：{stations_error}")

    if metrics_error:
        st.warning(f"Metrics 取得失敗：{metrics_error}")

    if station_ids:

        st.markdown("#### 各測站資料延遲")

        latency_rows = []

        for station_id in station_ids:

            metric = metrics_stations.get(station_id, {})

            packet_times = metric.get(
                "last_packet_received_at",
                {},
            )

            if not isinstance(packet_times, dict):
                packet_times = {}

            inference = metric.get("inference", {})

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
                    inference.get("last_inference_latency_ms")
                ),
                "最新樣本時間（UTC+8）": format_taipei_time(
                    metric.get("latest_sample_timestamp")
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
        st.info("目前沒有可用的測站資料。")

    st.markdown("#### API 回應時間")

    api_rows = [
        {
            "API": "/health",
            "回應時間": format_duration_ms(health_ms),
        },
        {
            "API": "/api/v1/stations",
            "回應時間": format_duration_ms(stations_ms),
        },
        {
            "API": "/api/v1/metrics",
            "回應時間": format_duration_ms(metrics_ms),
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

    # AI inference statistics
    st.divider()
    st.subheader("二、AI 推論統計")

    totals = {
        "submitted": 0,
        "replaced": 0,
        "completed": 0,
        "errors": 0,
    }

    for metric in metrics_stations.values():

        inference = metric.get("inference", {})

        if not isinstance(inference, dict):
            continue

        for key in totals:
            try:
                totals[key] += int(inference.get(key, 0) or 0)
            except (ValueError, TypeError):
                pass

    cols = st.columns(4)

    cols[0].metric("已提交", totals["submitted"])
    cols[1].metric("已取代", totals["replaced"])
    cols[2].metric("已完成", totals["completed"])
    cols[3].metric("錯誤數", totals["errors"])

    if metrics_stations:

        inference_rows = []

        for station_id, metric in metrics_stations.items():

            inference = metric.get("inference", {})

            if not isinstance(inference, dict):
                continue

            inference_rows.append({
                "測站": station_id,
                "最近推論延遲": format_duration_ms(
                    inference.get("last_inference_latency_ms")
                ),
                "最後推論開始時間（UTC+8）": format_taipei_time(
                    inference.get("last_inference_started_at")
                ),
                "最後推論完成時間（UTC+8）": format_taipei_time(
                    inference.get("last_inference_completed_at")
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
# Refresh every 1 second
# ============================================================

@st.fragment(run_every=WAVEFORM_REFRESH_SECONDS)
def live_waveform():

    st.divider()
    st.subheader("三、即時地震波形監看")

    station_ids = st.session_state.get(
        "eew_station_ids",
        [],
    )

    if not station_ids:
        st.info("正在等待測站清單...")
        return

    selected_station = st.selectbox(
        "選擇測站",
        station_ids,
        key="live_waveform_station",
    )

    # 裝置判斷只做一次，圖表與 slider 共用。
    is_mobile = is_mobile_client()

    # 手機版專用縮放 slider（Z/N/E 共用），放在圖表上方。
    # 放在 fragment 內：調整時只重跑本 fragment，圖表立即更新，
    # 且置於 API 請求之前，即使 API 暫時失敗 slider 也不會消失。
    # 電腦版不顯示，也不使用此設定。
    mobile_seconds = None
    if is_mobile:
        mobile_seconds = mobile_zoom_slider()

    waveform_data, waveform_error, waveform_ms = api_get(
        f"/api/v1/waveforms/{selected_station}",
        params={"seconds": API_WAVEFORM_SECONDS},
        timeout=15,
    )

    if waveform_error:
        st.warning(f"波形資料取得失敗：{waveform_error}")
        return

    if not isinstance(waveform_data, dict):
        st.warning("API 沒有回傳有效波形資料。")
        return

    components = waveform_data.get("components", {})

    if not isinstance(components, dict):
        st.warning("API 回傳的 components 格式不正確。")
        return

    # API 每次只回傳最新一段資料；在前端累積歷史樣本，
    # 不增加 seconds 參數，也不要求 API 回傳更多資料。
    waveform_data = merge_waveform_history(selected_station, waveform_data)
    sampling_rate = waveform_data.get("sampling_rate", 20.0)

    fig = create_waveform_figure(
        waveform_data,
        is_mobile=is_mobile,
        mobile_display_seconds=mobile_seconds,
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
        item = components.get(component, {})
        values = item.get("data", []) if isinstance(item, dict) else []
        counts[component] = len(values) if values else 0

    cols = st.columns(4)

    cols[0].metric("取樣率", f"{sampling_rate} Hz")
    cols[1].metric("Z 原始筆數", counts["Z"])
    cols[2].metric("N 原始筆數", counts["N"])
    cols[3].metric("E 原始筆數", counts["E"])

    # Waveform Buffer 狀態
    st.markdown("#### Waveform Buffer 狀態")

    buffer_status = waveform_data.get("buffer_status", {})
    if not isinstance(buffer_status, dict):
        buffer_status = {}

    buffer_samples = buffer_status.get("samples", {})
    if not isinstance(buffer_samples, dict):
        buffer_samples = {}

    segment_counts = buffer_status.get("segment_counts", {})
    if not isinstance(segment_counts, dict):
        segment_counts = {}

    buffer_cols = st.columns(4)

    buffer_cols[0].metric(
        "Buffer 有效",
        "是" if buffer_status.get("valid") is True
        else "否" if buffer_status.get("valid") is False
        else "—",
    )

    buffer_cols[1].metric(
        "Buffer 已滿",
        "是" if buffer_status.get("full") is True
        else "否" if buffer_status.get("full") is False
        else "—",
    )

    buffer_cols[2].metric(
        "Buffer 容量",
        metric_display(buffer_status.get("buffer_capacity")),
    )

    buffer_cols[3].metric(
        "所需樣本數",
        metric_display(buffer_status.get("required_samples")),
    )

    # 「連續樣本數」已從前端主要畫面移除（內容過長會被截斷）。
    # API 回傳的 continuous_samples 欄位與 buffer_status 資料皆未改動。
    buffer_cols = st.columns(3)

    for index, axis in enumerate(("Z", "N", "E")):
        buffer_cols[index].metric(
            f"{axis} Buffer 樣本數",
            metric_display(buffer_samples.get(axis, counts[axis])),
        )

    buffer_cols = st.columns(3)

    buffer_cols[0].metric(
        "重置次數",
        metric_display(buffer_status.get("reset_count")),
    )

    buffer_cols[1].metric(
        "資料間隙事件",
        metric_display(buffer_status.get("gap_event_count")),
    )

    buffer_cols[2].metric(
        "無效原因",
        metric_display(buffer_status.get("invalid_reason"), "無"),
    )

    if segment_counts:
        st.caption(
            "各分量 Segment 數量："
            + "｜".join(
                f"{axis}: {metric_display(segment_counts.get(axis))}"
                for axis in ("Z", "N", "E")
            )
        )

    st.caption(
        f"目前顯示最近 "
        f"{mobile_seconds if is_mobile else WAVEFORM_SECONDS}"
        f" 秒波形｜"
        f"每 {WAVEFORM_REFRESH_SECONDS} 秒更新｜"
        f"API 回應時間：{format_duration_ms(waveform_ms)}"
    )

    st.caption(
        "時間軸使用波形資料本身的 timestamps，"
        "並在 Streamlit 轉換為台灣時間 UTC+8。"
    )


# ============================================================
# Section 3: Upload status
# Refresh every 5 seconds
# ============================================================

@st.fragment(run_every=5)
def upload_monitor():

    st.divider()
    st.subheader("四、事件上傳與每日同步狀態")

    upload_data, upload_error, _ = api_get(
        "/api/v1/upload-status"
    )

    if upload_error:
        st.warning(f"上傳狀態取得失敗：{upload_error}")
        return

    statuses = get_upload_statuses(upload_data)

    if not statuses:
        st.info("目前沒有上傳任務狀態。")
        return

    task_names = [
        ("realtime_event", "即時事件上傳"),
        ("daily_sync", "每日同步"),
    ]

    cols = st.columns(2)

    for index, (task_key, display_name) in enumerate(task_names):

        task_info = statuses.get(task_key)

        with cols[index]:

            with st.container(border=True):

                st.markdown(f"**{display_name}**")

                if task_info is None:
                    st.info("尚無任務紀錄")
                    continue

                if not isinstance(task_info, dict):
                    st.info("目前沒有可讀取的任務資訊")
                    continue

                raw_status = task_info.get("status")

                display_status, status_type = (
                    translate_upload_status(raw_status)
                )

                if status_type == "success":
                    st.success(display_status)

                elif status_type == "error":
                    st.error(display_status)

                elif status_type == "warning":
                    st.warning(display_status)

                else:
                    st.info(display_status)

                updated_at = task_info.get("updated_at")

                st.markdown("**上次更新時間**")

                st.write(
                    format_taipei_time(updated_at)
                    + "（UTC+8）"
                )

    st.caption(
        "狀態與時間直接使用 API 回傳的任務紀錄。"
        "SUCCESS 代表該任務回報成功，不代表所有類型的事件資料都已存在 Dataset。"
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
    "資料由 FastAPI 提供，顯示時間統一使用台灣時間 UTC+8。"
)
