
import streamlit as st
import requests
import pandas as pd
from datetime import datetime

st.set_page_config(
    page_title="EEW 即時地震監控",
    page_icon="🌏",
    layout="wide",
)

st.title("🌏 EEW 即時地震監控")
st.caption("即時測站、波形、AI 推論與上傳任務狀態")

# 從 Streamlit Cloud Secrets 讀取 API 設定
API_URL = st.secrets.get("EEW_API_URL", "").rstrip("/")
API_TOKEN = st.secrets.get("EEW_API_TOKEN", "")

if not API_URL:
    st.error("尚未設定 EEW_API_URL。請至 Streamlit Cloud → App settings → Secrets 設定 API 網址。")
    st.stop()

HEADERS = {}
if API_TOKEN:
    HEADERS["Authorization"] = f"Bearer {API_TOKEN}"


def api_get(path, params=None, timeout=10):
    """呼叫 EEW FastAPI，統一處理連線與 HTTP 錯誤。"""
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
        return None, "無法連線至 API，請確認 Quick Tunnel 是否仍有效"
    except requests.exceptions.HTTPError as exc:
        status = exc.response.status_code if exc.response is not None else "未知"
        if status in (401, 403):
            return None, "API 驗證失敗，請檢查 EEW_API_TOKEN"
        return None, f"API HTTP 錯誤：{status}"
    except (ValueError, requests.exceptions.RequestException) as exc:
        return None, f"API 回應錯誤：{exc}"


def show_value(value, suffix=""):
    if value is None:
        return "—"
    if isinstance(value, bool):
        return "正常" if value else "異常"
    return f"{value}{suffix}"


def get_station_ids(station_data):
    """兼容 stations 回傳為字典或列表的格式。"""
    stations = station_data.get("stations", station_data)

    if isinstance(stations, dict):
        return list(stations.keys())

    if isinstance(stations, list):
        result = []
        for item in stations:
            if isinstance(item, dict):
                station_id = item.get("station") or item.get("station_id") or item.get("id")
                if station_id:
                    result.append(station_id)
        return result

    return []


def get_station_metrics(metrics_data, station_id):
    stations = metrics_data.get("stations", metrics_data)
    if isinstance(stations, dict):
        return stations.get(station_id, {})
    if isinstance(stations, list):
        for item in stations:
            if isinstance(item, dict):
                sid = item.get("station") or item.get("station_id") or item.get("id")
                if sid == station_id:
                    return item
    return {}


@st.fragment(run_every=5)
def live_dashboard():
    # 每 5 秒重新取得監控資料
    health, health_error = api_get("/health")
    stations_data, stations_error = api_get("/api/v1/stations")
    metrics_data, metrics_error = api_get("/api/v1/metrics")
    upload_data, upload_error = api_get("/api/v1/upload-status")

    st.caption(f"最後更新時間：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    # API / SeedLink 狀態
    st.subheader("系統連線狀態")

    if health_error:
        st.error(f"健康檢查失敗：{health_error}")
    else:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("API 狀態", show_value(health.get("status")))
        c2.metric("SeedLink", show_value(health.get("seedlink_connected")))
        c3.metric("測站數量", show_value(health.get("stations_count")))
        c4.metric("有效測站", show_value(health.get("stations_valid")))

    st.divider()

    # 測站資訊
    st.subheader("測站狀態")

    if stations_error:
        st.warning(f"無法取得測站資料：{stations_error}")
        station_ids = []
    else:
        station_ids = get_station_ids(stations_data)

        if station_ids:
            cols = st.columns(min(len(station_ids), 7))
            for index, station_id in enumerate(station_ids):
                with cols[index % len(cols)]:
                    station_metric = (
                        get_station_metrics(metrics_data, station_id)
                        if metrics_data else {}
                    )
                    buffer_valid = station_metric.get("buffer_valid")
                    buffer_full = station_metric.get("buffer_full")

                    st.markdown(f"**{station_id}**")
                    if buffer_valid is True:
                        st.success("資料有效")
                    elif buffer_valid is False:
                        st.warning("資料尚未有效")
                    else:
                        st.info("狀態未知")

                    if buffer_full is not None:
                        st.caption(f"Buffer：{'已滿' if buffer_full else '未滿'}")
        else:
            st.info("目前沒有測站資料。")

    st.divider()

    # 波形顯示
    st.subheader("即時三分量波形")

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
            timeout=15,
        )

        if waveform_error:
            st.warning(f"無法取得波形：{waveform_error}")
        else:
            components = waveform_data.get("components", {})

            for component in ["Z", "N", "E"]:
                component_data = components.get(component, {})
                values = component_data.get("data", [])
                timestamps = component_data.get("timestamps", [])

                st.markdown(f"**{component} 分量**")

                if values:
                    if timestamps and len(timestamps) == len(values):
                        try:
                            x_values = pd.to_datetime(timestamps, errors="coerce")
                            chart_data = pd.DataFrame(
                                {component: values},
                                index=x_values,
                            )
                            chart_data = chart_data[~chart_data.index.isna()]
                        except (TypeError, ValueError):
                            chart_data = pd.DataFrame({component: values})
                    else:
                        chart_data = pd.DataFrame({component: values})

                    if not chart_data.empty:
                        st.line_chart(chart_data, height=180)
                    else:
                        st.info("目前沒有可顯示的波形資料。")
                else:
                    st.info("目前沒有波形資料。")

            buffer_status = waveform_data.get("buffer_status", {})
            with st.expander("查看 Buffer 詳細資訊"):
                st.json(buffer_status)

    else:
        st.info("取得測站清單後，這裡會顯示三分量波形。")

    st.divider()

    # AI 推論統計
    st.subheader("AI 推論狀態")

    if metrics_error:
        st.warning(f"無法取得推論統計：{metrics_error}")
    elif metrics_data:
        metric_stations = metrics_data.get("stations", metrics_data)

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
                st.session_state.get("waveform_station", station_ids[0]),
            )
            inference = selected_metrics.get("inference", {})
            last_result = inference.get("last_result")

            with st.expander("查看目前測站的最後一次推論結果"):
                if last_result:
                    st.json(last_result)
                else:
                    st.info("目前尚無推論結果。")
    else:
        st.info("目前沒有推論統計資料。")

    st.divider()

    # 上傳任務狀態：僅呈現 API 回報的任務狀態，不代表 Recorder 事件已上傳
    st.subheader("上傳任務狀態")

    if upload_error:
        st.warning(f"無法取得上傳狀態：{upload_error}")
    elif upload_data:
        statuses = upload_data.get("statuses", upload_data)

        if isinstance(statuses, dict):
            for task_name, task_info in statuses.items():
                st.markdown(f"**{task_name}**")
                if task_info is None:
                    st.info("目前沒有狀態資料")
                elif isinstance(task_info, dict):
                    st.json(task_info)
                else:
                    st.write(task_info)
        else:
            st.json(upload_data)

        st.caption(
            "以上為 API 回報的上傳任務狀態；SUCCESS 不等同於 "
            "Recorder 完成事件波形已存在 Hugging Face Dataset。"
        )
    else:
        st.info("目前沒有上傳任務資料。")


live_dashboard()
