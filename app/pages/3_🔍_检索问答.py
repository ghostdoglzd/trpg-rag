# -*- coding: utf-8 -*-
"""检索问答页：选择 RAG，输入问题，检索并（可选）生成回答。"""
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import streamlit as st
from dotenv import load_dotenv

load_dotenv()

from config import DEFAULT_CONFIG
from service.retrieve_service import RetrieveService


def _generate_answer(query: str, context: str, book_name: str, mode: str) -> str:
    """基于检索结果用 DeepSeek 生成回答。"""
    from langchain_openai import ChatOpenAI

    llm = ChatOpenAI(
        model=DEFAULT_CONFIG.llm.model,
        api_key=DEFAULT_CONFIG.llm.api_key,
        base_url=DEFAULT_CONFIG.llm.base_url,
        temperature=0.3,
    )

    mode_hint = {
        "rule": "解释规则",
        "judge": "给出判定建议",
        "quote": "引用原文并标注出处",
        "narrative": "生成剧情/旁白描述",
    }[mode]

    prompt = f"""你是 {book_name} 的 TRPG 规则助手（守秘人/GM）。
请基于以下从规则书检索到的原文，回答玩家的提问。
要求：
1. 只基于给定的规则原文回答，不要编造规则书外的内容
2. 回答要清晰、准确，必要时引用具体规则条款
3. 标注出处（章节、页码）
4. 任务：{mode_hint}

【规则原文】
{context}

【玩家提问】
{query}

【回答】
"""
    resp = llm.invoke(prompt)
    return resp.content


st.set_page_config(page_title="检索问答", page_icon="🔍", layout="wide")
st.title("🔍 检索问答")

svc = RetrieveService(DEFAULT_CONFIG)
books = svc.list_books()

if not books:
    st.warning("暂无已构建的规则库，请先到「📤 上传构建」页面构建。")
    st.stop()

# ---- 侧边栏配置 ----
st.sidebar.header("⚙️ 检索设置")
book_name = st.sidebar.selectbox("选择规则库", books)
mode = st.sidebar.selectbox(
    "检索模式",
    ["rule", "judge", "quote", "narrative"],
    format_func=lambda m: {
        "rule": "📖 规则查询",
        "judge": "⚖️ 判定裁决",
        "quote": "📜 原文引用",
        "narrative": "🎭 剧情叙事",
    }[m],
)
top_k = st.sidebar.slider("返回条数", 3, 10, 5)
use_llm = st.sidebar.checkbox("用 LLM 生成回答", value=True,
                              help="基于检索结果用 DeepSeek 生成完整回答")

# ---- 查询输入 ----
query = st.text_input("🔎 你的问题", placeholder="如：理智值怎么判定？近战伤害怎么计算？")

if query:
    with st.spinner("检索中..."):
        results = svc.retrieve_dicts(query, book_name=book_name, top_k=top_k, mode=mode)

    if not results:
        st.warning("未检索到相关内容，请尝试换一种问法。")
    else:
        st.subheader(f"📄 检索结果（{len(results)} 条）")

        # 展示检索结果（含出处）
        for i, r in enumerate(results, 1):
            ctx = f"{r['chapter']}" + (f" > {r['section']}" if r["section"] else "")
            with st.expander(f"{i}. [{r['score']:.3f}] {ctx}（第{r['page']}页）", expanded=(i == 1)):
                st.markdown(r["text"])

        # ---- LLM 生成回答（可选）----
        if use_llm and DEFAULT_CONFIG.llm.api_key:
            st.divider()
            st.subheader("🤖 基于规则的回答")
            with st.spinner("DeepSeek 生成中..."):
                context = "\n\n".join(
                    f"[规则 {i+1} · {r['chapter']} 第{r['page']}页]\n{r['text']}"
                    for i, r in enumerate(results)
                )
                answer = _generate_answer(query, context, book_name, mode)
            st.markdown(answer)
        elif use_llm:
            st.info("未配置 LLM_API_KEY，仅展示检索结果。配置后可用 LLM 生成回答。")
elif use_llm:
    st.caption("输入问题后，将基于检索结果用 DeepSeek 生成回答。")
