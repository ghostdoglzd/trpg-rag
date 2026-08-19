# -*- coding: utf-8 -*-
"""上传构建页：上传规则书 PDF，保存到 data/rulebooks/，构建 RAG 索引。"""
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import streamlit as st
from dotenv import load_dotenv

load_dotenv()

from config import ContentType, DEFAULT_CONFIG
from service.index_manager import IndexManager

st.set_page_config(page_title="上传构建", page_icon="📤", layout="wide")
st.title("📤 上传规则书并构建 RAG")

mgr = IndexManager(DEFAULT_CONFIG, content_type=ContentType.RULEBOOK)
books = mgr.list_indexes()
existing_names = [b["name"] for b in books]

# 确保 data/rulebooks/ 目录存在
data_dir = DEFAULT_CONFIG.data_subdir(ContentType.RULEBOOK)
data_dir.mkdir(parents=True, exist_ok=True)


def save_upload_to_data(uploaded_file, book_name: str) -> Path:
    """把上传的 PDF 保存到 data/rulebooks/ 目录，返回路径。

    优先用书名作为文件名（data/rulebooks/{book_name}.pdf），保证可读可管理；
    若书名含非法字符，则退回用原始文件名。
    """
    import re
    safe_name = re.sub(r'[\\/:*?"<>|]', "_", book_name.strip())
    target = data_dir / f"{safe_name}.pdf"
    target.write_bytes(uploaded_file.getvalue())
    return target


st.subheader("① 填写规则书信息")
with st.form("upload"):
    book_name = st.text_input(
        "规则书名（标识用）",
        placeholder="如 COC7、忍神、DND5e",
        help="用于检索时区分不同规则书。上传的 PDF 会保存为 data/rulebooks/{书名}.pdf。",
    )
    uploaded_file = st.file_uploader(
        "上传规则书 PDF",
        type=["pdf"],
        help="上传后将自动保存到 data/rulebooks/ 文件夹，可复用。",
    )
    submitted = st.form_submit_button("🚀 开始构建")

if submitted:
    if not book_name.strip():
        st.error("请输入规则书名")
    elif uploaded_file is None:
        st.error("请上传 PDF 文件")
    else:
        # 保存上传的 PDF 到 data/rulebooks/ 目录
        pdf_path = save_upload_to_data(uploaded_file, book_name)
        st.success(f"文件已保存到：`{pdf_path}`")

        st.info(f"开始构建「{book_name.strip()}」... 解析 → 分块 → 向量化 → 索引")

        # 用占位符显示进度
        progress_bar = st.progress(0, text="解析 PDF...")

        # 分阶段更新进度（构建是阻塞的）
        from core.pdf_loader import parse_pdf
        progress_bar.progress(10, text="解析 PDF 结构...")
        parsed = parse_pdf(str(pdf_path))

        progress_bar.progress(30, text="分块中...")
        from core.chunker import chunk_book
        chunks = chunk_book(parsed)

        progress_bar.progress(50, text="向量化并构建索引（调用嵌入 API）...")
        # 同步构建（会调用 embedding API，可能需要几秒到几十秒）
        result = mgr.build_index_sync(str(pdf_path), book_name.strip())

        if result["status"] == "done":
            progress_bar.progress(100, text="构建完成")
            r = result["result"]
            st.success(
                f"✅ 构建完成！\n"
                f"- 规则书：{book_name.strip()}\n"
                f"- PDF 位置：`{pdf_path}`\n"
                f"- Chunk 数：{r['chunks']}\n"
                f"- 父文档：{r['parents']}\n"
                f"- 向量总数：{r['total_vectors']}"
            )
            st.balloons()
        else:
            progress_bar.progress(100, text="构建失败")
            st.error(f"❌ 构建失败：{result['error']}")

st.divider()

# ---- 已有规则书快捷选择 ----
st.subheader("② 或从已有 PDF 构建")
data_pdfs = list(data_dir.glob("*.pdf")) if data_dir.exists() else []
if data_pdfs:
    selected = st.selectbox("选择 data/rulebooks/ 目录下的 PDF", [p.name for p in data_pdfs])
    col1, col2 = st.columns([1, 2])
    if col1.button("构建此 PDF"):
        pdf_path = data_dir / selected
        # 用文件名作为书名（去掉 .pdf）
        auto_name = selected.replace(".pdf", "")
        st.info(f"构建「{auto_name}」... 这可能需要 10-60 秒")
        with st.spinner("构建中（解析→分块→向量化→索引）..."):
            result = mgr.build_index_sync(str(pdf_path), auto_name)
        if result["status"] == "done":
            r = result["result"]
            st.success(f"✅ 构建完成：{r['chunks']} chunks, {r['total_vectors']} 向量")
        else:
            st.error(f"❌ 失败：{result['error']}")
else:
    st.info("data/rulebooks/ 目录暂无 PDF，或请在该目录下放置规则书文件。")
