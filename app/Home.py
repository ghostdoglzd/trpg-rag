# -*- coding: utf-8 -*-
"""RAG 前端总览页。"""
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import streamlit as st
from dotenv import load_dotenv

load_dotenv()

from config import DEFAULT_CONFIG
from service.index_manager import IndexManager

st.set_page_config(page_title="TRPG 规则库 RAG", page_icon="📚", layout="wide")

st.title("📚 TRPG 规则库 RAG 管理")
st.caption("把任意 TRPG 规则书转换成可检索、可问答的 RAG 知识库")

# 总览
mgr = IndexManager(DEFAULT_CONFIG)
books = mgr.list_indexes()

col1, col2, col3 = st.columns(3)
col1.metric("已建 RAG", len(books))
total_chunks = sum(b["chunks"] for b in books)
col2.metric("总 Chunk 数", total_chunks)
col3.metric("可用接口", "Python / CLI / HTTP / MCP")

st.divider()

st.subheader("📚 已构建的规则库")
if books:
    import pandas as pd
    df = pd.DataFrame([
        {
            "规则书名": b["name"],
            "Chunk 数": b["chunks"],
            "父文档": b["parents"],
        }
        for b in books
    ])
    st.dataframe(df, width="stretch", hide_index=True)
else:
    st.info("尚未构建任何规则库。请到「📤 上传构建」页面上传规则书。")

st.divider()
st.subheader("🚀 快速开始")
st.markdown("""
- **📤 上传构建**：上传规则书 PDF → 构建索引 → 即可检索
- **🔍 检索问答**：选择一个规则库，输入问题，获取带出处的规则答案
- **📊 评测**：对规则库跑评测，量化检索效果
""")
