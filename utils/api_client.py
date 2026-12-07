
import requests
import streamlit as st


def get_api_config():
    """從 Streamlit Secrets 取得 API 設定。"""
    base_url = st.secrets.get("EEW_API_URL", "").rstrip("/")
    token = st.secrets.get("EEW_API_TOKEN", "")

    return base_url, token


def api_get(path, params=None, timeout=10):
    """
    呼叫 EEW FastAPI。

    Returns:
        tuple: (JSON資料, None) 或 (None, 錯誤訊息)
    """
    base_url, token = get_api_config()

    if not base_url:
        return None, "尚未設定 EEW_API_URL"

    headers = {}
    if token:
        headers["Authorization"] = f"Bearer {token}"

    url = f"{base_url}/{path.lstrip('/')}"

    try:
        response = requests.get(
            url,
            headers=headers,
            params=params,
            timeout=timeout,
        )
        response.raise_for_status()

        return response.json(), None

    except requests.exceptions.Timeout:
        return None, "API 連線逾時"

    except requests.exceptions.ConnectionError:
        return None, "無法連線至 API，請確認 Quick Tunnel 是否有效"

    except requests.exceptions.HTTPError as exc:
        status_code = (
            exc.response.status_code
            if exc.response is not None
            else "未知"
        )

        if status_code in (401, 403):
            return None, "API 驗證失敗，請檢查 EEW_API_TOKEN"

        return None, f"API HTTP 錯誤：{status_code}"

    except requests.exceptions.RequestException as exc:
        return None, f"API 請求錯誤：{exc}"

    except ValueError:
        return None, "API 回傳的內容不是有效 JSON"
