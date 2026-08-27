# -*- coding: utf-8 -*-
"""模组统一业务层：整合模组 RAG 的构建、检索、结构、标注能力。

这是 HTTP/MCP/web demo 的「统一业务逻辑」薄壳，模仿规则书的
IndexManager + RetrieveService 组合，但封装模组特有的能力：
  - 构建：模组解析器(parse_module) + 分块(module_to_chunks) + 可选标注应用
  - 检索：带 visible_filter 的分阶段防剧透检索 + GM 全量检索
  - 结构：暴露场景树/剧情阶段（供前端展示进度推进）
  - 标注：GM 准备阶段决定每个 chunk 是否可暴露给玩家 + 解锁条件
"""
import json
import threading
from pathlib import Path
from typing import Dict, List, Optional

from config import ContentType, RAGConfig, resolve_project_path
from core.indexer import IndexBuilder, list_books, to_safe_dir_name
from core.module_annotator import ModuleAnnotator
from core.module_chunker import module_to_chunks
from core.module_model import Condition, ModuleBook, VisibilityFilter
from core.module_parser import parse_module
from core.retriever import Retriever, clear_retriever_cache


def _scene_sort_key(scene_id: str):
    """scene_id 自然排序键：S-01 → (1, 1)，S-10 → (1, 10)。"""
    import re as _re
    m = _re.match(r"S-(\d+)", scene_id or "")
    return (1, int(m.group(1))) if m else (2, scene_id or "")


class ModuleService:
    """模组统一业务层。"""

    def __init__(self, config: RAGConfig):
        self.config = config
        self.content_type = ContentType.MODULE
        self._builder = IndexBuilder(config, content_type=ContentType.MODULE)
        # 标注器缓存：{book_name: ModuleAnnotator}（带锁，供 HTTP/MCP 并发）
        self._annotators: Dict[str, ModuleAnnotator] = {}
        self._lock = threading.Lock()
        # 标注文件保存目录
        self._annotation_root = resolve_project_path(config.data_dir) / "_annotations"

    # =====================================================================
    # 构建
    # =====================================================================
    def _resolve_annotation_path(self, book_name: str,
                                 annotation_path: Optional[str]) -> Path:
        """解析标注文件路径：显式传入优先，否则用默认落盘位置。

        默认位置：data/_annotations/{book_name}.json（decide_chunk 的落盘处）。
        """
        if annotation_path:
            return Path(annotation_path)
        return self._annotation_root / f"{book_name}.json"

    def build_index(self, pdf_path: str, book_name: str,
                    annotation_path: Optional[str] = None) -> dict:
        """同步构建模组索引（自动应用 GM 标注）。

        Args:
            pdf_path: 模组 PDF 路径
            book_name: 模组名
            annotation_path: 标注文件路径。None 时自动查找
                data/_annotations/{book_name}.json。

        Returns:
            {"status": "done"|"failed", "result": dict|None, "error": str|None}
            result 含 annotation 统计：{loaded, applied, total, warn}
        """
        try:
            pdf_path = str(resolve_project_path(pdf_path))
            if not Path(pdf_path).exists():
                return {"status": "failed", "error": f"文件不存在: {pdf_path}"}
            # 解析
            book = parse_module(pdf_path)
            # 解析阶段已识别的 GM 专用块数（audience=主持人）
            gm_from_parse = sum(1 for c in book.chunks if c.audience == "主持人")

            # 应用 GM 标注：显式路径优先，否则自动查找默认落盘位置
            ann_stat = {"loaded": 0, "applied": 0, "total": len(book.chunks),
                        "warn": "", "annotation_path": ""}
            ann_path = self._resolve_annotation_path(book_name, annotation_path)
            ann_stat["annotation_path"] = str(ann_path)
            if ann_path.exists():
                ann = ModuleAnnotator(book)
                loaded = ann.load(str(ann_path))
                applied = ann.apply_to_book()
                if loaded:
                    book.annotated = True
                ann_stat["loaded"] = loaded
                ann_stat["applied"] = applied
            else:
                # 无标注文件：告警（防剧透可能失效），但不阻断构建
                ann_stat["warn"] = (
                    f"未找到标注文件 {ann_path}，防剧透未启用；"
                    f"请用 module_list_chunks / module_decide_chunk 标注后重新构建，"
                    f"或调用 module_apply_annotations 就地更新。")

            # 分块入库
            cr = module_to_chunks(book)
            result = self._builder.build(book_name, cr, source_pdf=pdf_path)
            result["annotation"] = ann_stat
            result["gm_chunks_from_parse"] = gm_from_parse
            return {"status": "done", "result": result}
        except Exception as e:
            return {"status": "failed", "error": str(e)}

    # =====================================================================
    # 管理
    # =====================================================================
    def list_indexes(self) -> List[dict]:
        books = list_books(self.config, self.content_type)
        return [
            {
                "name": name,
                "type": info.get("type", self.content_type),
                "chunks": info["chunks"],
                "parents": info["parents"],
                "dir": info["dir"],
            }
            for name, info in books.items()
        ]

    def get_book_info(self, book_name: str) -> Optional[dict]:
        books = list_books(self.config, self.content_type)
        if book_name not in books:
            return None
        info = books[book_name]
        book_dir = self.config.book_index_dir(self.content_type, info["dir"])
        return {
            "name": book_name,
            "type": info.get("type", self.content_type),
            "chunks": info["chunks"],
            "parents": info["parents"],
            "dir": info["dir"],
            "has_faiss": (book_dir / "faiss.index").exists(),
            "has_bm25": (book_dir / "bm25.json").exists(),
        }

    def delete_index(self, book_name: str, delete_pdf: bool = True) -> bool:
        import shutil
        books = list_books(self.config, self.content_type)
        if book_name not in books:
            return False
        book_dir = self.config.book_index_dir(
            self.content_type, books[book_name]["dir"])
        if book_dir.exists():
            shutil.rmtree(book_dir)
        # 删除源 PDF
        if delete_pdf:
            source_pdf = books[book_name].get("source_pdf", "")
            if source_pdf:
                pdf_path = resolve_project_path(source_pdf)
                if pdf_path.exists():
                    try:
                        pdf_path.unlink()
                    except Exception:
                        pass
        del books[book_name]
        meta_path = self.config.index_subdir(self.content_type) / "_books.json"
        meta_path.write_text(json.dumps(books, ensure_ascii=False, indent=2),
                             encoding="utf-8")
        clear_retriever_cache(book_name, self.content_type)
        self._annotators.pop(book_name, None)
        return True

    # =====================================================================
    # 结构（场景树/剧情阶段）
    # =====================================================================
    def get_structure(self, book_name: str) -> Optional[dict]:
        """读取模组场景树与剧情阶段（从索引 chunks.json 聚合）。"""
        books = list_books(self.config, self.content_type)
        if book_name not in books:
            return None
        chunks_path = self.config.book_index_dir(
            self.content_type, books[book_name]["dir"]) / "chunks.json"
        if not chunks_path.exists():
            return None
        records = json.loads(chunks_path.read_text(encoding="utf-8"))
        scenes = {}
        for r in records:
            meta = r.get("meta", {})
            if not meta or r.get("is_parent"):
                continue
            sid = meta.get("scene_id", "")
            scenes.setdefault(sid, {
                "scene_id": sid,
                "label": meta.get("scene_label", ""),
                "stage": meta.get("stage", ""),
                "location": meta.get("location_text", ""),
                "chunks": 0,
                "is_background": bool(meta.get("is_background")),
            })["chunks"] += 1
        # 按 scene_id 排序（S-01, S-02... 保持剧情解析顺序）
        ordered = sorted(scenes.values(),
                         key=lambda s: _scene_sort_key(s["scene_id"]))
        all_stages = list(dict.fromkeys(s["stage"] for s in ordered))
        background_stages = list(dict.fromkeys(
            s["stage"] for s in ordered if s["is_background"]))
        plot_stages = [st for st in all_stages if st not in background_stages]
        return {
            "book": book_name,
            "stages": all_stages,
            "plot_stages": plot_stages,            # 线性剧情阶段（防剧透）
            "background_stages": background_stages,  # 背景/设定阶段（游戏开始前注入）
            "scenes": ordered,
        }

    # =====================================================================
    # 检索（核心：分阶段防剧透）
    # =====================================================================
    def _retriever(self, book_name: str) -> Retriever:
        return Retriever(self.config, book_name,
                         content_type=self.content_type)

    def retrieve(self, query: str, book_name: str, top_k: int = 5,
                 stage: Optional[str] = None, stage_order: Optional[List[str]] = None,
                 scene_id: Optional[str] = None, audience: str = "all",
                 met_conditions: Optional[List[str]] = None,
                 met_visits: Optional[Dict[str, int]] = None,
                 preferred_scene_id: Optional[str] = None,
                 context_k: int = 0) -> dict:
        """分阶段检索（防剧透）。

        stage 传入表示「玩家当前只推进到该阶段」，未解锁阶段被物理过滤。
        不传 stage（None）→ GM 全量检索（主持人全知）。
        stage_order：剧情阶段顺序（截至当前阶段语义）。**未传时自动从索引
        结构读取 plot_stages 注入**（见 2.1 修复），使语义从"精确匹配"自动
        升级为"截至当前阶段"，无需调用方（MCP/HTTP）传参。
        preferred_scene_id：偏好场景 id，该场景的 chunk 优先返回并按剧情顺序
        排列（减少跨场景污染，便于 LLM 主持当前场景）。
        context_k：相邻扩展数。>0 时对每个命中 chunk 追加同场景相邻 sequence
        的上下文块，避免场景很长/单块信息不足导致的剧情上下文割裂。
        """
        # 需要结构信息时读取一次（stage_order 注入 / top_k 自适应共用）
        struct = None
        if (stage and not stage_order) or preferred_scene_id:
            struct = self.get_structure(book_name) or {}

        # 2.1 修复：传了 stage 但未提供 stage_order 时，自动注入剧情阶段顺序，
        # 让"截至当前阶段"语义生效（否则 VisibilityFilter 走精确匹配，静默退化）。
        if stage and not stage_order and struct.get("plot_stages"):
            stage_order = struct["plot_stages"]

        # 2.3 修复：指定偏好场景时，top_k 按该场景 chunk 数自适应扩到
        # max(top_k, 场景块数 + context_k)，避免长场景（如第一场 22 块）
        # 因 top_k=5 检索不全导致 GM 被迫即兴发挥。
        if preferred_scene_id:
            for sc in struct.get("scenes", []):
                if sc.get("scene_id") == preferred_scene_id:
                    scene_len = int(sc.get("chunks", 0))
                    if scene_len > 0:
                        top_k = max(top_k, scene_len + context_k)
                    break

        vf = None
        if stage or scene_id:
            vf = VisibilityFilter(
                stage=stage, stage_order=stage_order or None,
                scene_id=scene_id, audience=audience,
                met_conditions=set(met_conditions or []),
                met_visits=met_visits or {},
            )
        retriever = self._retriever(book_name)
        results = retriever.retrieve_dicts(
            query, top_k=top_k, mode="narrative", visible_filter=vf,
            preferred_scene_id=preferred_scene_id, context_k=context_k)
        return {
            "query": query,
            "book": book_name,
            "stage": stage or None,          # None = GM 全量
            "player_limited": vf is not None,
            "stage_order": stage_order,      # 实际使用的阶段顺序（供调用方核对）
            "preferred_scene_id": preferred_scene_id or None,
            "context_k": context_k,
            "results": results,
        }

    def retrieve_gm(self, query: str, book_name: str, top_k: int = 5,
                    preferred_scene_id: Optional[str] = None,
                    context_k: int = 0) -> dict:
        """GM 全量检索（主持人全知，含未来剧情，供准备/前瞻调整）。"""
        return self.retrieve(query, book_name, top_k=top_k,
                             preferred_scene_id=preferred_scene_id,
                             context_k=context_k)

    # =====================================================================
    # 标注（GM 准备阶段决定曝光范围/条件）
    # =====================================================================
    def _get_annotator(self, book_name: str) -> Optional[ModuleAnnotator]:
        """获取（并缓存）某模组的标注器；需先解析模组 PDF。"""
        books = list_books(self.config, self.content_type)
        if book_name not in books:
            return None
        with self._lock:
            if book_name not in self._annotators:
                info = books[book_name]
                source_pdf = info.get("source_pdf", "")
                if not source_pdf:
                    return None
                src_path = resolve_project_path(source_pdf)
                if not src_path.exists():
                    return None
                book = parse_module(str(src_path))
                ann = ModuleAnnotator(book)
                # 加载已有标注
                ann_path = self._annotation_root / f"{book_name}.json"
                if ann_path.exists():
                    ann.load(str(ann_path))
                self._annotators[book_name] = ann
            return self._annotators[book_name]

    def list_chunks(self, book_name: str,
                    scene_id: Optional[str] = None) -> dict:
        """列出某模组的待标注 chunk（暴露视角/条件/文本供 GM 审阅）。"""
        ann = self._get_annotator(book_name)
        if ann is None:
            return {"error": f"模组 {book_name} 未找到或缺少源 PDF"}
        chunks = ann.list_chunks(scene_id=scene_id)
        return {"book": book_name, "total": len(chunks),
                "annotated": ann.stats()["annotated"], "chunks": chunks}

    def decide_chunk(self, book_name: str, chunk_id: str,
                     expose_to_player: Optional[bool] = None,
                     audience: Optional[str] = None,
                     conditions: Optional[List[dict]] = None,
                     note: Optional[str] = None) -> dict:
        """GM 决策：决定某 chunk 是否可暴露给玩家 + 解锁条件。"""
        ann = self._get_annotator(book_name)
        if ann is None:
            return {"error": f"模组 {book_name} 未找到或缺少源 PDF"}
        conds = [Condition(**c) for c in (conditions or [])]
        ok = ann.decide(chunk_id, expose_to_player=expose_to_player,
                        audience=audience,
                        conditions=conds if conds else None,
                        note=note)
        if not ok:
            return {"error": f"未找到 chunk {chunk_id}"}
        # 持久化
        ann_path = self._annotation_root / f"{book_name}.json"
        ann.save(str(ann_path))
        a = ann.get_annotation(chunk_id)
        return {"chunk_id": chunk_id,
                "expose_to_player": a.expose_to_player,
                "audience": a.effective_audience(),
                "conditions": a.conditions}

    def adopt_auto_conditions(self, book_name: str, chunk_id: str) -> dict:
        """把某 chunk 的自动抽取条件采纳为正式生效条件（让条件披露机制跑通）。

        3.1 修复：auto_ 条件默认不干预检索；GM 审阅后可用此方法一键转正，
        采纳后即参与防剧透过滤，并落盘标注文件。
        """
        ann = self._get_annotator(book_name)
        if ann is None:
            return {"error": f"模组 {book_name} 未找到或缺少源 PDF"}
        ok = ann.adopt_auto_conditions(chunk_id)
        if not ok:
            return {"error": f"未找到 chunk {chunk_id} 或该块无自动抽取条件"}
        ann_path = self._annotation_root / f"{book_name}.json"
        ann.save(str(ann_path))
        a = ann.get_annotation(chunk_id)
        return {"chunk_id": chunk_id, "adopted": True,
                "conditions": a.conditions if a else []}

    def get_annotation(self, book_name: str,
                       chunk_id: Optional[str] = None):
        """查询标注。

        chunk_id 为 None → 返回模组标注统计；否则返回单个 chunk 的标注决策。
        """
        ann = self._get_annotator(book_name)
        if ann is None:
            return {"error": f"模组 {book_name} 未找到或缺少源 PDF"}
        if chunk_id:
            a = ann.get_annotation(chunk_id)
            if a is None:
                return None
            return {"chunk_id": chunk_id,
                    "expose_to_player": a.expose_to_player,
                    "audience": a.effective_audience(),
                    "conditions": a.conditions}
        return {"book": book_name, "stats": ann.stats()}

    def get_annotated_ids(self, book_name: str) -> set:
        """返回已标注的 chunk id 集合。"""
        ann = self._get_annotator(book_name)
        if ann is None:
            return set()
        return set(ann.list_annotated_ids())

    # =====================================================================
    # 方案B：更新已构建索引（标注后直接 patch meta，不重新 embedding）
    # =====================================================================
    def apply_annotations(self, book_name: str,
                          annotation_path: Optional[str] = None) -> dict:
        """把 GM 标注直接 patch 到已构建的索引（chunks.json 的 meta），不重建。

        原理（方案B成立的根本）：
          - 向量（embedding）只由 chunk 的 text 生成，与 meta 无关；
          - 检索过滤（VisibilityFilter.is_visible）只读 meta。
          因此标注（audience/conditions）改动不需要重新 embedding，
          只需就地更新 chunks.json 的 meta，即可让防剧透立即生效。

        Args:
            book_name: 模组名
            annotation_path: 标注文件路径。None 时默认读取
                data/_annotations/{book_name}.json（即 decide_chunk 的落盘位置）。

        Returns:
            {"status": "ok", "applied": n, "total": m, "matched_annotations": k}
            或 {"status": "failed", "error": "..."}
        """
        import re as _re
        books = list_books(self.config, self.content_type)
        if book_name not in books:
            return {"status": "failed", "error": f"模组 {book_name} 未找到或未建索引"}
        # 标注文件
        ann_path = Path(annotation_path) if annotation_path else \
            self._annotation_root / f"{book_name}.json"
        if not ann_path.exists():
            return {"status": "failed",
                    "error": f"标注文件不存在: {ann_path}（请先调用 decide_chunk 标注）"}
        # 定位已构建索引
        book_dir = self.config.book_index_dir(
            self.content_type, books[book_name]["dir"])
        chunks_path = book_dir / "chunks.json"
        if not chunks_path.exists():
            return {"status": "failed", "error": f"索引数据不存在: {chunks_path}"}

        records = json.loads(chunks_path.read_text(encoding="utf-8"))
        total = len([r for r in records if not r.get("is_parent")])

        # 用标注器加载标注，并就地 patch records 的 meta
        ann = ModuleAnnotator(ModuleBook())
        loaded = ann.load(str(ann_path))
        applied = ann.apply_to_records(records)

        # 写回 + 清除检索缓存（缓存里持有旧 meta，必须清掉）
        chunks_path.write_text(
            json.dumps(records, ensure_ascii=False), encoding="utf-8")
        clear_retriever_cache(book_name, self.content_type)

        return {
            "status": "ok",
            "book": book_name,
            "loaded_annotations": loaded,   # 标注文件里有多少条
            "applied": applied,             # 实际 patch 了多少条 chunk 记录
            "total": total,                 # 索引里多少条非父 chunk
            "annotation_path": str(ann_path),
        }
