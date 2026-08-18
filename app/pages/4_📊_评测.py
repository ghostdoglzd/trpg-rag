# -*- coding: utf-8 -*-
"""评测页：对规则库运行评测，量化检索效果。"""
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import streamlit as st
from dotenv import load_dotenv

load_dotenv()

from config import DEFAULT_CONFIG
from service.retrieve_service import RetrieveService
from core.evaluate import load_test_set, evaluate_retriever
from core.retriever import get_retriever

st.set_page_config(page_title="评测", page_icon="📊", layout="wide")
st.title("📊 检索效果评测")

svc = RetrieveService(DEFAULT_CONFIG)
books = svc.list_books()

if not books:
    st.warning("暂无已构建的规则库")
    st.stop()

st.sidebar.header("⚙️ 评测设置")
book_name = st.sidebar.selectbox("选择规则库", books)
top_k = st.sidebar.slider("Top-K", 1, 10, 5)

# 可用测试集
benchmarks_dir = Path(__file__).resolve().parent.parent.parent / "benchmarks"
available_sets = {}
for f in benchmarks_dir.glob("test_set*.json"):
    # 根据测试集文件名匹配规则书
    label = f.stem.replace("test_set", "").strip("_") or book_name
    available_sets[label] = str(f)

st.subheader("🔬 运行评测")
st.markdown("评测指标：**Recall@k**（命中率，期望规则出现在前 k 条的比例）和 **MRR**（平均倒数排名）。")

default_label = book_name
test_set_options = list(available_sets.keys())
selected_label = st.selectbox("选择测试集", test_set_options, index=test_set_options.index(default_label) if default_label in test_set_options else 0)

col1, col2 = st.columns([1, 2])
if col1.button("🚀 运行评测", type="primary"):
    testset_path = available_sets[selected_label]
    try:
        retriever = get_retriever(DEFAULT_CONFIG, book_name)
        test_set = load_test_set(testset_path)

        def rf(query, kwargs):
            return retriever.retrieve(query, top_k=kwargs.get("top_k", top_k))

        with st.spinner(f"评测中（{len(test_set)} 条查询）..."):
            summary = evaluate_retriever(rf, test_set, top_k=top_k)

        # 展示结果
        c1, c2, c3 = st.columns(3)
        c1.metric("Recall@k", f"{summary.recall_at_k:.1%}")
        c2.metric("MRR", f"{summary.mrr:.3f}")
        c3.metric("命中数", f"{summary.hits}/{summary.total}")

        st.divider()
        st.subheader("📈 分类别命中率")
        for cat, stt in summary.by_category.items():
            st.progress(stt["recall_at_k"], text=f"{cat}: {stt['hits']}/{stt['total']} ({stt['recall_at_k']:.0%})")

        st.divider()
        st.subheader("❌ 未命中的查询")
        misses = [r for r in summary.results if not r.hit]
        if misses:
            for r in misses:
                st.markdown(f"- **{r.query}**（{r.category}）→ 实际 top1：{r.top_chapter}>{r.top_section}")
        else:
            st.success("全部命中！")

        # 详细结果表
        st.divider()
        st.subheader("📋 详细结果")
        import pandas as pd
        df = pd.DataFrame([
            {
                "查询": r.query,
                "类别": r.category,
                "命中": "✓" if r.hit else "✗",
                "排名": r.rank if r.rank > 0 else "-",
                "top1": f"{r.top_chapter}>{r.top_section}",
            }
            for r in summary.results
        ])
        st.dataframe(df, width="stretch", hide_index=True)

    except FileNotFoundError as e:
        st.error(str(e))
    except Exception as e:
        st.error(f"评测失败：{e}")
