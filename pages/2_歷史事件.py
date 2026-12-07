
import streamlit as st
from utils.hf_client import get_dataset_info

st.set_page_config(
    page_title="EEW 歷史事件",
    page_icon="📂",
    layout="wide",
)

st.title("📂 歷史事件")
st.caption("Hugging Face Dataset 歷史事件資料庫")

DATASET_ID = "u11210013/EEW_recorder_events"
DATASET_URL = f"https://huggingface.co/datasets/{DATASET_ID}"

st.subheader("Dataset 連線狀態")

with st.spinner("正在連線至 Hugging Face Dataset..."):
    dataset_info, error = get_dataset_info()

if error:
    st.error("Dataset 連線失敗")
    st.warning(error)
    st.link_button("前往 Hugging Face Dataset", DATASET_URL)

elif dataset_info:
    st.success("成功連線至 Hugging Face Dataset")

    col1, col2 = st.columns(2)

    with col1:
        st.metric("資料檔案數量", dataset_info["file_count"])

    with col2:
        st.metric(
            "歷史事件資料",
            "有資料" if dataset_info["has_events"] else "尚無資料",
        )

    st.markdown(f"**Dataset：** `{dataset_info['dataset_id']}`")
    st.link_button("開啟 Hugging Face Dataset", DATASET_URL)

    st.divider()

    if not dataset_info["has_events"]:
        st.info("目前沒有歷史事件資料")
        st.caption(
            "當 Recorder 完成事件錄製並成功上傳至 Dataset 後，"
            "這裡才會顯示歷史事件資料。"
        )
    else:
        st.subheader("Dataset 檔案清單")

        for file_path in dataset_info["files"]:
            st.write(f"📄 {file_path}")
