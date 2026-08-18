# -*- coding: utf-8 -*-
"""RAG 管理页：列出、查看、删除 RAG。"""
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import streamlit as st
from dotenv import load_dotenv

load_dotenv()

from config import DEFAULT_CONFIG
from service.index_manager import IndexManager

st.set_page_config(page_title="RAG 管理", page_icon="📚", layout="wide")
st.title("📚 RAG 管理")

mgr = IndexManager(DEFAULT_CONFIG)
books = mgr.list_indexes()

# ---- 新建 RAG ----
st.subheader("➕ 新建 RAG")
with st.form("new_rag"):
    new_name = st.text_input("规则书名（标识用，如 COC7 / 忍神）",
                             placeholder="输入唯一书名标识")
    submitted = st.form_submit_button("登记新规则书")
    if submitted and new_name.strip():
        # 检查是否已存在
        existing = [b["name"] for b in books]
        if new_name.strip() in existing:
            st.warning("该书名已存在索引")
        else:
            st.success(f"已登记「{new_name.strip()}」。请到「📤 上传构建」页面上传 PDF 并构建。")
            st.rerun()

st.divider()

# ---- 已有 RAG 列表 ----
st.subheader("📂 已有 RAG")
if not books:
    st.info("暂无已构建的 RAG")
else:
    for book in books:
        with st.container(border=True):
            c1, c2, c3, c4, c5 = st.columns([3, 1, 1, 1, 1])
            c1.markdown(f"**{book['name']}**")
            c2.metric("Chunks", book["chunks"])
            c3.metric("父文档", book["parents"])
            # 查看详情
            if c4.button("查看", key=f"info_{book['name']}"):
                info = mgr.get_book_info(book["name"])
                st.json({
                    "书名": info["name"],
                    "Chunks": info["chunks"],
                    "父文档": info["parents"],
                    "索引目录": info["dir"],
                    "FAISS 索引": info["has_faiss"],
                    "BM25 索引": info["has_bm25"],
                })
            # 删除
            if c5.button("🗑️ 删除", key=f"del_{book['name']}", type="primary"):
                mgr.delete_index(book["name"])
                st.success(f"已删除「{book['name']}」")
                st.rerun()

st.divider()
st.caption("提示：删除 RAG 会移除其 FAISS 向量库、BM25 索引和元数据，不可恢复。")
