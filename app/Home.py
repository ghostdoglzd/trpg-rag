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
from service.module_service import ModuleService

st.set_page_config(page_title="TRPG RAG", page_icon="📚", layout="wide")

st.title("📚 TRPG RAG 管理")
st.caption("把任意 TRPG 规则书和模组转换成可检索、可问答的 RAG 知识库")

# 总览
mgr = IndexManager(DEFAULT_CONFIG)
mod_svc = ModuleService(DEFAULT_CONFIG)
books = mgr.list_indexes()
modules = mod_svc.list_indexes()

col1, col2, col3, col4 = st.columns(4)
col1.metric("规则库", len(books))
col2.metric("模组", len(modules))
total_chunks = sum(b["chunks"] for b in books) + sum(m["chunks"] for m in modules)
col3.metric("总 Chunk 数", total_chunks)
col4.metric("可用接口", "Python / CLI / HTTP / MCP")

st.divider()

st.subheader("📚 已构建的规则库")
if books:
    import pandas as pd
    df = pd.DataFrame([
        {"类型": "规则书", "名称": b["name"], "Chunk 数": b["chunks"],
         "父文档": b["parents"]} for b in books
    ])
    st.dataframe(df, width="stretch", hide_index=True)
else:
    st.info("尚未构建任何规则库。请到「📤 上传构建」页面上传规则书。")

st.subheader("🎭 已构建的模组")
if modules:
    import pandas as pd
    dfm = pd.DataFrame([
        {"类型": "模组", "名称": m["name"], "Chunk 数": m["chunks"],
         "父文档": m["parents"]} for m in modules
    ])
    st.dataframe(dfm, width="stretch", hide_index=True)
else:
    st.info("尚未构建任何模组。")

st.divider()
st.subheader("🚀 快速开始")
st.markdown("""
- **📤 上传构建**：上传规则书 PDF → 构建索引 → 即可检索
- **🔍 检索问答**：选择一个规则库，输入问题，获取带出处的规则答案
- **🎭 模组 RAG**：模组分阶段防剧透检索 + GM 准备标注
- **📊 评测**：对规则库跑评测，量化检索效果
""")
