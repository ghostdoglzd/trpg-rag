# -*- coding: utf-8 -*-
"""模组 RAG 工作台：分阶段防剧透检索 + GM 标注。

供 GM 使用：选择模组、设定玩家当前进度（阶段）、检索剧情信息（未解锁阶段
被物理过滤不剧透）；并在准备阶段审阅每个 chunk，决定其曝光范围/解锁条件。
"""
import sys
import json
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import streamlit as st
from dotenv import load_dotenv

load_dotenv()

from config import DEFAULT_CONFIG
from service.module_service import ModuleService

st.set_page_config(page_title="模组 RAG", page_icon="🎭", layout="wide")
st.title("🎭 模组 RAG 工作台")
st.caption("分阶段防剧透检索 + GM 准备标注")

svc = ModuleService(DEFAULT_CONFIG)
modules = svc.list_indexes()

if not modules:
    st.warning("暂无已构建的模组索引，请先构建模组。")
    st.stop()

module_names = [m["name"] for m in modules]
book_name = st.sidebar.selectbox("选择模组", module_names)

# 场景结构
structure = svc.get_structure(book_name)
stages = structure["stages"] if structure else []

tab_retrieve, tab_annotate, tab_structure = st.tabs(
    ["🔍 分阶段检索", "✍️ GM 标注", "🗺️ 场景结构"])

# ===========================================================================
# Tab 1: 分阶段检索（防剧透）
# ===========================================================================
with tab_retrieve:
    st.subheader("🔍 分阶段检索（防剧透）")

    # 检索模式：GM 全量 / 玩家分阶段
    mode = st.radio(
        "检索视角", ["GM 全量（主持人全知）", "玩家（分阶段防剧透）"],
        index=0)

    current_stage = None
    if mode == "玩家（分阶段防剧透）":
        current_stage = st.selectbox(
            "玩家当前到达的剧情阶段", stages,
            help="未解锁阶段的内容将被物理过滤，绝不剧透给玩家。")

    top_k = st.slider("返回条数", 3, 10, 5)
    query = st.text_input(
        "🔎 查询内容", placeholder="如：调查员在黑水溪镇能查到什么线索？")

    if query:
        with st.spinner("检索中..."):
            if mode == "GM 全量（主持人全知）":
                res = svc.retrieve_gm(query, book_name, top_k=top_k)
            else:
                res = svc.retrieve(query, book_name, top_k=top_k,
                                   stage=current_stage, stage_order=stages)
        results = res["results"]

        if not results:
            st.warning("未检索到相关内容。")
        else:
            limited = res.get("player_limited", False)
            if limited:
                st.info(f"🔒 玩家受限视角（到「{current_stage}」），已过滤未解锁内容")
            else:
                st.info("👁️ GM 全量视角，可看到全部剧情（含未来内容）")
            st.subheader(f"📄 检索结果（{len(results)} 条）")
            for i, r in enumerate(results, 1):
                meta = r.get("meta", {})
                stage = meta.get("stage", "")
                scene = meta.get("scene_label", r.get("chapter", ""))
                btype = meta.get("block_type", "")
                title = f"{i}. [{r['score']:.3f}] {scene}"
                if stage:
                    title += f"（{stage}）"
                if btype:
                    title += f" · {btype}"
                with st.expander(title, expanded=(i == 1)):
                    if meta.get("conditions"):
                        st.caption("⚠️ 该块需满足条件才可披露：" +
                                   ", ".join(c["desc"] for c in meta["conditions"]))
                    st.markdown(r["text"])

# ===========================================================================
# Tab 2: GM 标注（准备阶段决定曝光范围/条件）
# ===========================================================================
with tab_annotate:
    st.subheader("✍️ GM 标注：决定每个 chunk 是否可暴露给玩家")
    st.caption("在准备阶段审阅每个信息块（含完整内容），决定其曝光范围与解锁条件。")

    chunks = svc.list_chunks(book_name)
    if "error" in chunks:
        st.error(chunks["error"])
    else:
        total = chunks.get("total", 0)
        annotated = chunks.get("annotated", 0)
        st.metric("已标注", f"{annotated} / {total}")

        # 过滤：只看未标注 / 全部
        view_filter = st.radio("显示", ["全部", "仅未标注"], index=0, horizontal=True)
        views = chunks["chunks"]
        if view_filter == "仅未标注":
            views = [v for v in views if v["id"] not in svc.get_annotated_ids(book_name)]

        if not views:
            st.info("没有可标注的块。")
        else:
            for view in views:
                cid = view["id"]
                has_ann = cid in svc.get_annotated_ids(book_name)
                with st.expander(
                        f"{cid} ｜ {view['scene']}（{view['stage']}）"
                        f"｜ {view['block_type']}"
                        + ("  [已标注]" if has_ann else ""),
                        expanded=False):
                    st.markdown(f"**场景**: {view['scene']} | **阶段**: {view['stage']}"
                                f" | **类型**: {view['block_type']}"
                                f" | **序列**: {view['sequence']}")
                    if view.get("location_text"):
                        st.caption(f"📍 地点: {view['location_text']}")
                    if view.get("auto_conditions"):
                        st.caption("~ 自动建议条件: " +
                                   ", ".join(c["desc"] for c in view["auto_conditions"]))

                    # 显示完整内容
                    st.markdown("**📄 内容：**")
                    st.markdown(view["text"])

                    st.divider()
                    # 当前标注状态
                    cur = svc.get_annotation(book_name, cid)
                    default_idx = 1  # 默认"仅主持人"？
                    if cur and cur.get("expose_to_player") is True:
                        default_idx = 0
                    expose = st.radio(
                        "是否可暴露给玩家？",
                        ["可暴露（all）", "仅主持人（主持人）"],
                        index=default_idx, key=f"exp_{cid}")
                    cond_desc = st.text_input(
                        "解锁条件（可选，如：侦查成功）",
                        value=(cur.get("conditions", [{}])[0].get("desc", "")
                               if cur and cur.get("conditions") else ""),
                        help="留空表示无条件可见", key=f"cond_{cid}")
                    if st.button("✅ 保存该块决策", key=f"btn_{cid}"):
                        conds = []
                        if cond_desc.strip():
                            conds = [{"id": f"gm_{cid}", "type": "check",
                                      "desc": cond_desc, "skill": "",
                                      "required_result": "success", "target": ""}]
                        result = svc.decide_chunk(
                            book_name, cid,
                            expose_to_player=(expose == "可暴露（all）"),
                            conditions=conds or None)
                        if "error" in result:
                            st.error(result["error"])
                        else:
                            st.success("已保存决策")
                            st.rerun()

# ===========================================================================
# Tab 3: 场景结构
# ===========================================================================
with tab_structure:
    st.subheader("🗺️ 场景结构与剧情阶段")
    if structure:
        st.write("**剧情阶段顺序**：", " → ".join(structure["stages"]))
        st.divider()
        for sc in structure["scenes"]:
            with st.expander(f"{sc['scene_id']} · {sc['label']} "
                             f"（{sc['stage']}）", expanded=False):
                st.write(f"📍 地点：{sc['location']} | 🧩 信息块：{sc['chunks']} 个")
