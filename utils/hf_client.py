
from huggingface_hub import HfApi
import streamlit as st


def get_dataset_id():
    """從 Streamlit Secrets 取得 Dataset ID。"""
    return st.secrets.get(
        "HF_DATASET_ID",
        "u11210013/EEW_recorder_events",
    )


def get_dataset_files():
    """
    取得 Hugging Face Dataset 的檔案清單。

    Returns:
        tuple: (資料檔案清單, None) 或 (None, 錯誤訊息)
    """
    dataset_id = get_dataset_id()

    try:
        api = HfApi()

        all_files = api.list_repo_files(
            repo_id=dataset_id,
            repo_type="dataset",
        )

        # 排除 Git 與一般說明文件，只保留可能承載事件資料的檔案
        metadata_files = {
            ".gitattributes",
            "README.md",
        }

        event_files = [
            file_path
            for file_path in all_files
            if file_path not in metadata_files
            and not file_path.startswith(".")
        ]

        return event_files, None

    except Exception as exc:
        return None, f"無法連線至 Hugging Face Dataset：{exc}"


def get_dataset_info():
    """取得 Dataset 基本資訊與事件檔案數量。"""
    files, error = get_dataset_files()

    if error:
        return None, error

    return {
        "dataset_id": get_dataset_id(),
        "file_count": len(files),
        "files": files,
        "has_events": len(files) > 0,
    }, None
