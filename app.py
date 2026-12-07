
import streamlit as st
import requests
import pandas as pd

from datetime import datetime, timezone


# ============================================================
# 頁面設定
# ============================================================

st.set_page_config(
    page_title="EEW 即時地震監控",
    page_icon="🌏",
    layout="wide",
)

st.title("🌏 EEW 即時地震監控")
st.caption("即時測站、三分量波形、資料延遲、AI 推論與上傳任務狀態")


# ============================================================
# API 設定
# ============================================================

API_URL = st.secrets.get("EEW_API_URL", "").rstrip("/")
API_TOKEN = st.secrets.get("EEW_API_TOKEN", "")

if not API_URL:
    st.error("尚未設定 EEW_API_URL，請檢查 Streamlit Secrets。")
    st.stop()

HEADERS = {}

if API_TOKEN:
    HEADERS["Authorization"] = f"Bearer {API_TOKEN}"


def api_get(path, params=None, timeout=15):
    """呼叫 EEW FastAPI，統一處理錯誤。"""

    url = f"{API_URL}/{path.lstrip('/')}"

    try:
        response = requests.get(
            url,
            headers=HEADERS,
            params=params,
            timeout=timeout,
        )

        response.raise_for_status()
        return response.json(), None

    except requests.exceptions.Timeout:
        return None, "API 連線逾時"

    except requests.exceptions.ConnectionError:
        return None, "無法連線至 API，請確認 Cloudflare Tunnel"

    except requests.exceptions.HTTPError as exc:
        status = (
            exc.response.status_code
            if exc.response is not None
            else "未知"
        )

        if status in (401, 403):
            return None, "API 驗證失敗，請檢查 EEW_API_TOKEN"

        return None, f"API HTTP 錯誤：{status}"

    except (ValueError, requests.exceptions.RequestException) as exc:
        return None, f"API 回應錯誤：{exc}"


# ============================================================
# 共用資料處理函式
# ============================================================

def get_station_ids(station_data):
    """取得測站 ID，兼容字典與列表格式。"""

    if not isinstance(station_data, dict):
        return []

    stations = station_data.get("stations", station_data)

    if isinstance(stations, dict):
        return list(stations.keys())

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

        return result

    return []


def get_station_metrics(metrics_data, station_id):
    """取得單一測站的 Metrics。"""

    if not isinstance(metrics_data, dict):
        return {}

    stations = metrics_data.get("stations", metrics_data)

    if isinstance(stations, dict):
        result = stations.get(station_id, {})
        return result if isinstance(result, dict) else {}

    if isinstance(stations, list):
        for item in stations:
            if not isinstance(item, dict):
                continue

            sid = (
                item.get("station")
                or item.get("station_id")
                or item.get("id")
            )

            if sid == station_id:
                return item

    return {}


def format_latency(value):
    """將毫秒延遲轉換成容易閱讀的格式。"""

    if value is None:
        return "—"

    try:
        value = float(value)
    except (TypeError, ValueError):
        return "—"

    if value < 1000:
        return f"{value:.0f} ms"

    return f"{value / 1000:.2f} 秒"


def parse_timestamp(value):
    """解析 ISO 時間或 Unix 時間戳。"""

    if value is None:
        return None

    try:
        if isinstance(value, (int, float)):
            return datetime.fromtimestamp(
                value,
                tz=timezone.utc,
            )

        result = pd.to_datetime(
            value,
            utc=True,
            errors="coerce",
        )

        if pd.isna(result):
            return None

        return result.to_pydatetime()

    except (TypeError, ValueError, OverflowError):
        return None


def format_timestamp(value):
    """顯示時間，統一使用台灣時間。"""

    dt = parse_timestamp(value)

    if dt is None:
        return "—"

    return dt.astimezone().strftime("%Y-%m-%d %H:%M:%S")


def packet_age(value):
    """計算最後收到封包距離現在多久。"""

    dt = parse_timestamp(value)

    if dt is None:
        return "—"

    now = datetime.now(timezone.utc)
    seconds = max(0, (now - dt).total_seconds())

    if seconds < 60:
        return f"{seconds:.1f} 秒前"

    if seconds < 3600:
        return f"{seconds / 60:.1f} 分鐘前"

    return f"{seconds / 3600:.1f} 小時前"


def get_component_packet_time(station_metric, component):
    """取得 Z/N/E 最後收到封包的時間。"""

    packet_info = station_metric.get("last_packet_received_at", {})

    if isinstance(packet_info, dict):
        return packet_info.get(component)

    return None


# ============================================================
# 波形繪圖
# ============================================================

def plot_waveform(component, component_data, seconds, sampling_rate):
    """依照指定秒數繪製 Unix 時間戳波形。"""

    if not isinstance(component_data, dict):
        st.info(f"{component} 分量目前沒有資料。")
        return

    values = component_data.get("data", [])
    timestamps = component_data.get("timestamps", [])

    if not values:
        st.info(f"{component} 分量目前沒有資料。")
        return

    if len(timestamps) != len(values):
        st.warning(
            f"{component} 分量的時間戳與資料筆數不一致，"
            "暫時使用樣本序號顯示。"
        )

        chart_data = pd.DataFrame({
            component: pd.to_numeric(
                pd.Series(values),
                errors="coerce",
            )
        })

        chart_data = chart_data.dropna()

        if not chart_data.empty:
            st.line_chart(
                chart_data,
                height=180,
            )

        return

    try:
        values_series = pd.to_numeric(
            pd.Series(values),
            errors="coerce",
        )

        timestamps_series = pd.to_numeric(
            pd.Series(timestamps),
            errors="coerce",
        )

        chart_data = pd.DataFrame({
            "timestamp": timestamps_series,
            component: values_series,
        })

        chart_data = chart_data.dropna()

        # 依照使用者選擇的時間範圍，
        # 只顯示最後 N 秒的資料。
        expected_samples = int(seconds * sampling_rate)

        if expected_samples > 0:
            chart_data = chart_data.tail(expected_samples)

        # API timestamps 是 Unix 秒，
        # 必須指定 unit="s"，不能使用 Pandas 預設奈秒。
        chart_data["time"] = pd.to_datetime(
            chart_data["timestamp"],
            unit="s",
            utc=True,
            errors="coerce",
        )

        chart_data = chart_data.dropna(subset=["time"])

        chart_data = chart_data.set_index("time")

        chart_data = chart_data[[component]]

        if chart_data.empty:
            st.info(f"{component} 分量沒有可繪製的有效資料。")
            return

        st.line_chart(
            chart_data,
            height=180,
        )

        st.caption(
            f"資料筆數：{len(chart_data)}｜"
            f"取樣率：{sampling_rate} Hz｜"
            f"顯示範圍：最近 {seconds} 秒"
        )

    except (TypeError, ValueError, OverflowError) as exc:
        st.warning(f"{component} 波形處理失敗：{exc}")


# ============================================================
# 即時監控主畫面
# ============================================================

@st.fragment(run_every=5)
def live_dashboard():

    # 每 5 秒重新取得 API 資料
    health, health_error = api_get("/health")
    stations_data, stations_error = api_get("/api/v1/stations")
    metrics_data, metrics_error = api_get("/api/v1/metrics")
    upload_data, upload_error = api_get("/api/v1/upload-status")

    st.caption(
        "最後更新時間："
        + datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S")
    )

    # ========================================================
    # 1. 系統連線狀態
    # ========================================================

    st.subheader("一、系統連線狀態")

    if health_error:
        st.error(f"健康檢查失敗：{health_error}")

    else:
        c1, c2, c3, c4 = st.columns(4)

        c1.metric(
            "API 狀態",
            health.get("status", "未知"),
        )

        c2.metric(
            "SeedLink",
            "正常" if health.get("seedlink_connected") else "異常",
        )

        c3.metric(
            "測站數量",
            health.get("stations_count", "—"),
        )

        c4.metric(
            "有效測站",
            health.get("stations_valid", "—"),
        )

    st.divider()

    # ========================================================
    # 2. 測站狀態與資料延遲
    # ========================================================

    st.subheader("二、測站狀態與資料延遲")

    if stations_error:
        st.warning(f"無法取得測站資料：{stations_error}")
        station_ids = []

    else:
        station_ids = get_station_ids(stations_data)

    if station_ids:

        # 測站狀態卡片
        cols = st.columns(min(len(station_ids), 7))

        for index, station_id in enumerate(station_ids):

            station_metric = get_station_metrics(
                metrics_data,
                station_id,
            )

            with cols[index % len(cols)]:

                st.markdown(f"**{station_id}**")

                buffer_valid = station_metric.get("buffer_valid")
                buffer_full = station_metric.get("buffer_full")

                if buffer_valid is True:
                    st.success("資料有效")

                elif buffer_valid is False:
                    st.warning("資料尚未有效")

                else:
                    st.info("狀態未知")

                if buffer_full is not None:
                    st.caption(
                        "Buffer：" +
                        ("已滿" if buffer_full else "未滿")
                    )

        # 各測站延遲表格
        st.markdown("#### 各測站資料延遲")

        latency_rows = []

        for station_id in station_ids:

            station_metric = get_station_metrics(
                metrics_data,
                station_id,
            )

            latency = station_metric.get("data_latency_ms")

            latest_sample = station_metric.get(
                "latest_sample_timestamp"
            )

            packet_times = {
                component: get_component_packet_time(
                    station_metric,
                    component,
                )
                for component in ["Z", "N", "E"]
            }

            latency_rows.append({
                "測站": station_id,
                "Buffer 有效": (
                    "是"
                    if station_metric.get("buffer_valid") is True
                    else "否"
                    if station_metric.get("buffer_valid") is False
                    else "未知"
                ),
                "資料延遲": format_latency(latency),
                "最新樣本時間": format_timestamp(latest_sample),
                "Z 最後封包": packet_age(packet_times["Z"]),
                "N 最後封包": packet_age(packet_times["N"]),
                "E 最後封包": packet_age(packet_times["E"]),
            })

        st.dataframe(
            pd.DataFrame(latency_rows),
            use_container_width=True,
            hide_index=True,
        )

        st.caption(
            "資料延遲使用 API 回傳的 data_latency_ms；"
            "封包時間則依各分量 last_packet_received_at 計算。"
        )

    else:
        st.info("目前沒有測站資料。")

    if metrics_error:
        st.warning(f"無法取得測站 Metrics：{metrics_error}")

    st.divider()

    # ========================================================
    # 3. 即時三分量波形
    # ========================================================

    st.subheader("三、即時三分量波形")

    if station_ids:

        selected_station = st.selectbox(
            "選擇測站",
            station_ids,
            key="waveform_station",
        )

        waveform_seconds = st.select_slider(
            "顯示時間範圍（秒）",
            options=[10, 30, 60, 120, 180],
            value=60,
            key="waveform_seconds",
        )

        waveform_data, waveform_error = api_get(
            f"/api/v1/waveforms/{selected_station}",
            params={"seconds": waveform_seconds},
            timeout=20,
        )

        if waveform_error:
            st.warning(f"無法取得波形：{waveform_error}")

        elif waveform_data:

            components = waveform_data.get("components", {})

            sampling_rate = waveform_data.get(
                "sampling_rate",
                20.0,
            )

            st.caption(
                f"測站：{selected_station}｜"
                f"取樣率：{sampling_rate} Hz｜"
                f"API 要求範圍：{waveform_data.get('requested_seconds', waveform_seconds)} 秒"
            )

            for component in ["Z", "N", "E"]:

                st.markdown(f"**{component} 分量**")

                plot_waveform(
                    component,
                    components.get(component, {}),
                    waveform_seconds,
                    sampling_rate,
                )

            buffer_status = waveform_data.get(
                "buffer_status",
                {},
            )

            with st.expander("查看 Buffer 詳細資訊"):
                st.json(buffer_status)

    else:
        st.info("取得測站清單後，這裡會顯示三分量波形。")

    st.divider()

    # ========================================================
    # 4. AI 推論統計
    # ========================================================

    st.subheader("四、AI 推論狀態")

    if metrics_data:

        metric_stations = metrics_data.get(
            "stations",
            metrics_data,
        )

        if isinstance(metric_stations, dict):
            station_metrics_list = metric_stations.values()

        elif isinstance(metric_stations, list):
            station_metrics_list = metric_stations

        else:
            station_metrics_list = []

        submitted = 0
        replaced = 0
        completed = 0
        errors = 0

        for item in station_metrics_list:

            if not isinstance(item, dict):
                continue

            inference = item.get("inference", {})

            submitted += inference.get("submitted", 0) or 0
            replaced += inference.get("replaced", 0) or 0
            completed += inference.get("completed", 0) or 0
            errors += inference.get("errors", 0) or 0

        c1, c2, c3, c4 = st.columns(4)

        c1.metric("已提交", submitted)
        c2.metric("已取代", replaced)
        c3.metric("已完成", completed)
        c4.metric("錯誤數", errors)

        if station_ids:

            selected_metrics = get_station_metrics(
                metrics_data,
                st.session_state.get(
                    "waveform_station",
                    station_ids[0],
                ),
            )

            inference = selected_metrics.get("inference", {})
            last_result = inference.get("last_result")

            with st.expander("查看目前測站最後一次推論結果"):

                if last_result:
                    st.json(last_result)

                else:
                    st.info("目前尚無推論結果。")

    else:
        st.info("目前沒有推論統計資料。")

    st.divider()

    # ========================================================
    # 5. 上傳任務狀態
    # ========================================================

    st.subheader("五、上傳任務狀態")

    if upload_error:
        st.warning(f"無法取得上傳狀態：{upload_error}")

    elif upload_data:

        statuses = upload_data.get(
            "statuses",
            upload_data,
        )

        if isinstance(statuses, dict):

            for task_name, task_info in statuses.items():

                with st.container(border=True):

                    st.markdown(f"#### {task_name}")

                    if task_info is None:
                        st.info("目前沒有狀態資料")
                        continue

                    if not isinstance(task_info, dict):
                        st.write(task_info)
                        continue

                    status = task_info.get(
                        "status",
                        "未知",
                    )

                    if status == "SUCCESS":
                        st.success(f"任務狀態：{status}")

                    elif status in ["FAILED", "ERROR"]:
                        st.error(f"任務狀態：{status}")

                    else:
                        st.info(f"任務狀態：{status}")

                    c1, c2, c3 = st.columns(3)

                    c1.metric(
                        "嘗試次數",
                        task_info.get("attempt_count", "—"),
                    )

                    verified = task_info.get("verified")

                    c2.metric(
                        "驗證狀態",
                        (
                            "已驗證"
                            if verified is True
                            else "未驗證"
                            if verified is False
                            else "未知"
                        ),
                    )

                    cleanup = task_info.get("cleanup_allowed")

                    c3.metric(
                        "清理許可",
                        (
                            "允許"
                            if cleanup is True
                            else "不允許"
                            if cleanup is False
                            else "未知"
                        ),
                    )

                    st.caption(
                        f"目標：{task_info.get('target_id', '—')}"
                    )

                    st.caption(
                        f"建立時間：{task_info.get('created_at', '—')}"
                    )

                    st.caption(
                        f"更新時間：{task_info.get('updated_at', '—')}"
                    )

                    if task_info.get("task_id"):
                        with st.expander("查看任務 ID"):
                            st.code(task_info["task_id"])

        else:
            st.json(upload_data)

        st.caption(
            "注意：這裡顯示的是 API 回報的任務狀態。"
            "SUCCESS 不等同於 Recorder 完成事件波形已存在 Hugging Face Dataset。"
        )

    else:
        st.info("目前沒有上傳任務資料。")


# ============================================================
# 執行即時監控
# ============================================================

live_dashboard()
