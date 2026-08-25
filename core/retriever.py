# -*- coding: utf-8 -*-
"""混合检索器：FAISS 向量 + BM25 关键词 + RRF 融合 + 父子文档扩展。

设计目标：适配「任意 TRPG 规则书」的检索需求。
核心思路：
  - BM25 精确匹配专有名词/术语（TRPG 规则问答的常态）
  - 向量检索兜住「同义改写 / 口语化表达」
  - 两者同时检索，按查询特征动态加权，用 RRF 融合重排。
  - 检索到子 chunk 后，返回其父文档（章节）补全上下文。
"""
import json
import re
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# 预载 faiss（必须在模块加载阶段完成首次 import）。
# 原因：faiss 的 DLL 加载（Loader Lock）若发生在后台线程、而另一线程（如 MCP
# 请求线程）同时等待 threading.Lock，Windows 上会互锁 → 冷启动首查卡死。
# 统一在 import 本模块时（通常为主线程）完成加载，后续 _load/_vector_search
# 里的 import faiss 均为缓存命中，杜绝并发 DLL 加载窗口。
import faiss  # noqa: F401

from config import ContentType, RAGConfig, RetrievalConfig
from core.indexer import (
    BM25Index, _build_embeddings, _to_float32, list_books, to_safe_dir_name,
)
from core.reranker import Reranker
from core.terms import TermIndex


# ---------------------------------------------------------------------------
# 返回结构
# ---------------------------------------------------------------------------

@dataclass
class RetrieveResult:
    """单个检索结果（含出处元数据）。"""
    text: str
    page: int
    chapter: str
    section: str
    score: float          # RRF 融合后的分数
    chunk_id: str = ""
    parent_text: str = ""  # 父文档（章节）文本，供上下文补全
    meta: dict = field(default_factory=dict)  # 额外元数据（模组：scene/stage/conditions 等）

    def to_dict(self) -> dict:
        d = {
            "text": self.text,
            "page": self.page,
            "chapter": self.chapter,
            "section": self.section,
            "score": round(self.score, 4),
            "chunk_id": self.chunk_id,
            "parent_text": self.parent_text,
        }
        if self.meta:
            d["meta"] = self.meta
        return d


# ---------------------------------------------------------------------------
# 查询特征检测（决定 BM25 / 向量的权重）
# ---------------------------------------------------------------------------

# TRPG 常见专有名词特征（用于提高 BM25 权重）
TRPG_TERM_HINTS = re.compile(
    r"(技能|检定|理智|理智值|克苏鲁|神话|法术|伤害|攻击|防御|闪避|"
    r"格斗|射击|追逐|疯狂|孤注一掷|大成功|大失败|属性|力量|敏捷|"
    r"体质|外貌|意志|教育|幸运|护甲|职业|背景|SAN|DEX|STR|POW|INT|"
    r"APP|EDU|LUCK|HP|KP|骰|掷|判定|对抗|奖励骰|惩罚骰)"
)


def detect_query_type(query: str) -> Dict[str, float]:
    """检测查询类型，返回 {bm25_weight, vector_weight}。

    规则：
      - 短查询（≤8字）偏 BM25（TRPG 术语查询常态）
      - 含 TRPG 专有名词 → 提高 BM25 权重
      - 长句（>20字）且无专有名词 → 偏向量（口语化改写）
    """
    q = query.strip()
    length = len(q)
    has_term = bool(TRPG_TERM_HINTS.search(q))

    # 基础权重：TRPG 偏精确匹配
    bm25_w = 0.6
    vector_w = 0.4

    if has_term:
        # 含专有名词，强烈偏 BM25
        bm25_w, vector_w = 0.7, 0.3
    elif length > 20:
        # 长句无术语，偏向量（口语化/改写）
        bm25_w, vector_w = 0.3, 0.7
    elif length <= 8:
        # 短查询，偏 BM25
        bm25_w, vector_w = 0.65, 0.35

    return {"bm25_weight": bm25_w, "vector_weight": vector_w}


# ---------------------------------------------------------------------------
# RRF 融合
# ---------------------------------------------------------------------------

def rrf_fuse(
    bm25_hits: List[Tuple[str, float]],
    vector_hits: List[Tuple[str, float]],
    bm25_weight: float = 0.6,
    vector_weight: float = 0.4,
    k: int = 60,
    top_k: int = 5,
) -> List[Tuple[str, float]]:
    """RRF（Reciprocal Rank Fusion）融合两路检索结果。

    Args:
        bm25_hits: [(chunk_id, score)] 已按分数降序
        vector_hits: [(chunk_id, score)] 已按分数降序
        bm25_weight / vector_weight: 两路权重
        k: RRF 平滑参数（默认 60）
        top_k: 返回条数

    Returns:
        [(chunk_id, fused_score)] 按融合分数降序
    """
    fused: Dict[str, float] = {}
    for rank, (cid, _) in enumerate(bm25_hits, start=1):
        fused[cid] = fused.get(cid, 0.0) + bm25_weight * (1.0 / (k + rank))
    for rank, (cid, _) in enumerate(vector_hits, start=1):
        fused[cid] = fused.get(cid, 0.0) + vector_weight * (1.0 / (k + rank))

    ranked = sorted(fused.items(), key=lambda x: -x[1])[:top_k]
    return ranked


# ---------------------------------------------------------------------------
# 检索器
# ---------------------------------------------------------------------------

def resolve_book_dir(config: RAGConfig, content_type: str,
                     book_name: str) -> Path:
    """按书名解析实际索引目录（从 _books.json 注册表）。

    优先用注册表记录的 dir（避免因书名书写差异重算目录名导致找不到）；
    注册表无该书名时，回退用 to_safe_dir_name 重算（兼容旧逻辑），
    并尝试用安全目录名在注册表中模糊匹配（容错书名如「行于泰拉」vs「行于泰拉v0.3」）。
    """
    books = list_books(config, content_type)
    # 1. 精确书名命中
    if book_name in books:
        return config.book_index_dir(content_type, books[book_name]["dir"])
    # 2. 回退：用安全目录名重算
    safe = to_safe_dir_name(book_name)
    fallback = config.book_index_dir(content_type, safe)
    # 3. 模糊匹配：某本书的 dir == safe（书名书写差异但目录名恰好一致）
    for name, info in books.items():
        if info.get("dir") == safe:
            return fallback
        # 4. 书名包含匹配（如传入「行于泰拉」匹配注册表「行于泰拉v0.3」）
        if name in book_name or book_name in name:
            return config.book_index_dir(content_type, info["dir"])
    return fallback


class Retriever:
    """混合检索器：加载某本规则书/模组的索引，提供检索接口。"""

    def __init__(self, config: RAGConfig, book_name: str,
                 content_type: str = ContentType.RULEBOOK):
        self.config = config
        self.book_name = book_name
        self.content_type = content_type
        # 惰性初始化锁：并发检索同实例时保护 embeddings/reranker 仅构建一次
        self._init_lock = threading.Lock()
        self._load()

    def _load(self):
        """加载 FAISS 索引、chunk 记录、BM25 索引。"""
        import faiss

        book_dir = resolve_book_dir(self.config, self.content_type,
                                    self.book_name)

        # FAISS
        self.index = faiss.read_index(str(book_dir / "faiss.index"))

        # chunk 记录（顺序 = FAISS 行号）
        self.records = json.loads(
            (book_dir / "chunks.json").read_text(encoding="utf-8")
        )
        # id -> 记录 映射
        self.record_by_id = {r["id"]: r for r in self.records}
        # parent_id -> 父文档文本
        self.parent_by_id = {
            r["id"]: r["text"]
            for r in self.records if r.get("is_parent")
        }

        # BM25（仅子 chunk）
        self.bm25 = BM25Index.load(book_dir / "bm25.json")
        # 术语索引（可选，存在则加载）
        self.term_index = TermIndex.load(book_dir / "terms.json")
        # 嵌入对象 / 重排器（惰性构建，检索时才需要）
        self._embeddings = None
        self._reranker = None
        # 场景内 sequence 索引（模组相邻 chunk 定位用）：
        #   scene_seq_index[(scene_id, sequence)] = record
        self.scene_seq_index: Dict[Tuple[str, int], dict] = {}
        # 父文档内子 chunk 顺序索引（规则书相邻 chunk 定位用）：
        #   parent_children[parent_id] = [child_record, ...]（按 records 顺序）
        self.parent_children: Dict[str, List[dict]] = {}
        for rec in self.records:
            if rec.get("is_parent"):
                continue
            meta = rec.get("meta") or {}
            if meta.get("scene_id") and not rec.get("is_parent"):
                seq = int(meta.get("sequence", 0) or 0)
                self.scene_seq_index[(meta["scene_id"], seq)] = rec
            pid = rec.get("parent_id")
            if pid:
                self.parent_children.setdefault(pid, []).append(rec)

    @property
    def embeddings(self):
        with self._init_lock:
            if self._embeddings is None:
                self._embeddings = _build_embeddings(self.config.embed)
            return self._embeddings

    @property
    def reranker(self):
        with self._init_lock:
            if self._reranker is None:
                self._reranker = Reranker(self.config)
            return self._reranker

    # ---- 向量检索 ----
    def _vector_search(self, query: str, top_k: int) -> List[Tuple[str, float]]:
        import faiss
        qv = _to_float32([_embed_query_cached(self.embeddings, query)])
        faiss.normalize_L2(qv)
        D, I = self.index.search(qv, top_k)
        hits = []
        for idx, score in zip(I[0], D[0]):
            if idx < 0 or idx >= len(self.records):
                continue
            hits.append((self.records[idx]["id"], float(score)))
        return hits

    # ---- BM25 检索 ----
    def _bm25_search(self, query: str, top_k: int) -> List[Tuple[str, float]]:
        if self.bm25 is None:
            return []
        return self.bm25.search(query, top_k)

    # ---- 可见性过滤（模组等特殊内容类型）----
    @staticmethod
    def _meta_visible(rec: dict, visible_filter) -> bool:
        """判断一条 chunk 记录在可见性过滤器下是否可见（硬约束）。

        visible_filter 为 None 时全量可见（GM 准备/规则书查询）。
        复用 VisibilityFilter.is_visible（单一实现，见 module_model）。
        """
        if visible_filter is None:
            return True
        return visible_filter.is_visible(rec.get("meta") or {})

    # ---- 混合检索（核心入口）----
    def retrieve(
        self,
        query: str,
        top_k: Optional[int] = None,
        mode: str = "rule",
        visible_filter=None,
        preferred_scene_id: Optional[str] = None,
        context_k: int = 0,
    ) -> List[RetrieveResult]:
        """混合检索。

        Args:
            query: 查询文本
            top_k: 返回条数（默认取配置）
            mode: 查询模式（rule/judge/quote/narrative）
            visible_filter: 可见性过滤器（模组用）。None=全量可见。
                未解锁的模组块会被硬过滤，不进入最终结果（防剧透）。
            preferred_scene_id: 偏好场景 id（模组用）。指定后，属于该场景
                的 chunk 优先返回，且同场景内按 sequence 排序（保持剧情线），
                减少跨场景污染。
            context_k: 相邻扩展数（模组用）。>0 时，对每个命中 chunk 追加
                同一场景内、sequence 相邻的 context_k 个前后 chunk，避免因
                分块过细/单块信息不足导致的剧情上下文割裂（适合场景很长、
                信息量大的情况）。

        Returns:
            List[RetrieveResult] 按融合分数降序
        """
        rc: RetrievalConfig = self.config.retrieval
        top_k = top_k or rc.top_k

        # 查询特征检测 → 动态权重
        weights = detect_query_type(query)
        bm25_w = weights["bm25_weight"]
        vector_w = weights["vector_weight"]

        # 两路检索（粗召回，数量给 Reranker 留余地；
        # 有可见性过滤时放大召回，过滤后再取 top_k）
        recall = rc.rerank_candidates if rc.use_rerank else top_k * 2
        if visible_filter is not None:
            recall = max(recall, top_k * 4)
        bm25_hits = self._bm25_search(query, recall)
        vector_hits = self._vector_search(query, recall)

        # RRF 融合（融合后仍取较多候选，供 Reranker 精排）
        fused = rrf_fuse(
            bm25_hits, vector_hits,
            bm25_weight=bm25_w, vector_weight=vector_w,
            k=rc.rrf_k, top_k=recall,
        )

        # 术语索引强信号（可选，默认关闭）：查询命中术语 → 相关 chunk 直接进入候选
        term_chunk_ids: List[str] = []
        if rc.use_term_index and self.term_index is not None:
            term_chunk_ids = self.term_index.matched_chunk_ids(query, top_k=top_k)

        # 过滤父文档（父文档是章节标题，不参与精排/作为结果，仅作上下文）
        child_cands = [
            (cid, rec)
            for cid, _ in fused
            if (rec := self.record_by_id.get(cid))
            and not rec.get("is_parent")
            and self._meta_visible(rec, visible_filter)
        ]

        # 术语命中的 chunk 若不在候选里，追加进去（作为强信号）
        seen = {cid for cid, _ in child_cands}
        for cid in term_chunk_ids:
            if cid not in seen and cid in self.record_by_id:
                rec = self.record_by_id[cid]
                if not rec.get("is_parent"):
                    child_cands.append((cid, rec))
                    seen.add(cid)

        # 偏好场景的全部 chunk 也纳入候选（保证该场景内容完整返回，
        # 即使某些块相似度低未被召回——解决「剧情内容被相似度排序丢失」问题）
        if preferred_scene_id:
            for rec in self.record_by_id.values():
                if rec.get("is_parent"):
                    continue
                if rec.get("meta", {}).get("scene_id") != preferred_scene_id:
                    continue
                if rec["id"] in seen:
                    continue
                if not self._meta_visible(rec, visible_filter):
                    continue
                child_cands.append((rec["id"], rec))
                seen.add(rec["id"])

        # 偏好场景的候选优先（按 sequence 排序后前置），保证其在 top_k 内
        if preferred_scene_id:
            child_cands.sort(key=lambda pair: (
                pair[1].get("meta", {}).get("scene_id") != preferred_scene_id,
                int(pair[1].get("meta", {}).get("sequence", 0) or 0),
            ))

        # 组装候选：需要精排的，先映射回 (chunk_id, text)
        if rc.use_rerank and child_cands:
            reranked = self.reranker.rerank(
                query,
                [(cid, rec["text"]) for cid, rec in child_cands],
                top_n=top_k,
            )
            final_order = [
                (cid, score) for cid, score in reranked
            ]
        else:
            # 未启用 Reranker 或候选为空：按融合分数排序
            final_order = [
                (cid, 0.0) for cid, _ in child_cands[:top_k]
            ]

        # 组装结果
        results: List[RetrieveResult] = []
        for cid, score in final_order:
            rec = self.record_by_id.get(cid)
            if not rec:
                continue
            parent_text = ""
            if rec.get("parent_id"):
                parent_text = self.parent_by_id.get(rec["parent_id"], "")
            results.append(RetrieveResult(
                text=rec["text"],
                page=rec["page"],
                chapter=rec["chapter"],
                section=rec["section"],
                score=score,
                chunk_id=cid,
                parent_text=parent_text,
                meta=rec.get("meta") or {},
            ))

        # 相邻上下文扩展（模组用）：为命中的每个 chunk 追加同场景相邻 sequence 的块
        if context_k > 0:
            results = self._expand_context(results, context_k, visible_filter)

        # 场景优先级重排（模组用）：偏好场景的 chunk 前置，且同场景内按 sequence 排序
        if preferred_scene_id:
            results = self._reorder_by_scene(results, preferred_scene_id)
        return results

    def _expand_context(
        self,
        results: List["RetrieveResult"],
        context_k: int,
        visible_filter=None,
    ) -> List["RetrieveResult"]:
        """为每个命中 chunk 追加相邻上下文块（保持文档/剧情连续，泛用）。

        定位相邻块的方式（按内容类型自动选择）：
          - 模组：用 (scene_id, sequence) 索引，仅在同一场景内扩展（不跨场景）
          - 规则书：用父文档内子 chunk 顺序，仅在同一父文档（章节）内扩展
        扩展的块按原顺序插入，标记为 is_context=True（供调用方区分）。
        """
        if not self.scene_seq_index and not self.parent_children:
            return results
        expanded: Dict[str, RetrieveResult] = {}
        order: List[str] = []

        def _build(rec: dict, is_context: bool = False) -> RetrieveResult:
            parent_text = ""
            if rec.get("parent_id"):
                parent_text = self.parent_by_id.get(rec["parent_id"], "")
            meta = dict(rec.get("meta") or {})
            meta["is_context"] = is_context
            return RetrieveResult(
                text=rec["text"], page=rec["page"], chapter=rec["chapter"],
                section=rec["section"], score=0.0, chunk_id=rec["id"],
                parent_text=parent_text, meta=meta,
            )

        def _append(r: RetrieveResult):
            if r.chunk_id not in expanded:
                expanded[r.chunk_id] = r
                order.append(r.chunk_id)

        # 收集相邻候选：(offset, record)，按 |offset| 升序追加
        def _neighbors(rec: dict) -> List[tuple]:
            """返回该 chunk 的相邻候选 [(offset, record), ...]。"""
            meta = rec.get("meta") or {}
            cands = []
            # 模组：同场景相邻 sequence
            sid = meta.get("scene_id")
            seq = int(meta.get("sequence", 0) or 0)
            if sid and seq:
                for delta in range(1, context_k + 1):
                    for offset in (-delta, delta):
                        neigh = self.scene_seq_index.get((sid, seq + offset))
                        if neigh is not None:
                            cands.append((delta, neigh))
            # 规则书：同父文档内相邻 chunk（按 records 顺序）
            pid = rec.get("parent_id")
            if pid and pid in self.parent_children:
                siblings = self.parent_children[pid]
                try:
                    idx = next(i for i, s in enumerate(siblings)
                               if s["id"] == rec["id"])
                except StopIteration:
                    idx = -1
                for delta in range(1, context_k + 1):
                    for offset in (-delta, delta):
                        j = idx + offset
                        if 0 <= j < len(siblings):
                            cands.append((delta, siblings[j]))
            return cands

        # 先收集已有结果（保序）
        for r in results:
            _append(r)

        # 对每个命中块，扩展相邻上下文（扩展块标记为 is_context=True）
        for r in results:
            rec = self.record_by_id.get(r.chunk_id) or {}
            for delta, neigh in sorted(_neighbors(rec), key=lambda x: x[0]):
                if not self._meta_visible(neigh, visible_filter):
                    continue
                _append(_build(neigh, is_context=True))

        # 按顺序组装回列表（保持已有结果顺序，新增上下文紧随其后）
        out = [expanded[cid] for cid in order]
        return out

    @staticmethod
    def _reorder_by_scene(results: List["RetrieveResult"],
                          scene_id: str) -> List["RetrieveResult"]:
        """按偏好场景重排：命中场景的 chunk 前置（按 sequence 排序），其余置后。"""
        def seq_of(r: "RetrieveResult") -> int:
            return int(r.meta.get("sequence", 0) or 0)

        def in_scene(r: "RetrieveResult") -> bool:
            return r.meta.get("scene_id") == scene_id

        in_scene_items = sorted(
            (r for r in results if in_scene(r)), key=seq_of)
        rest = [r for r in results if not in_scene(r)]
        # 保底：若偏好场景无内容，则原样返回（避免丢失跨场景有用结果）
        if not in_scene_items:
            return results
        return in_scene_items + rest

    def retrieve_dicts(self, query: str, top_k: Optional[int] = None,
                       mode: str = "rule", visible_filter=None,
                       preferred_scene_id: Optional[str] = None,
                       context_k: int = 0) -> List[dict]:
        """返回 dict 列表（供接口层序列化）。"""
        return [r.to_dict() for r in self.retrieve(
            query, top_k, mode, visible_filter, preferred_scene_id, context_k)]


# ---------------------------------------------------------------------------
# 查询向量缓存（P2-1：避免相同查询反复调用在线 embedding API）
# ---------------------------------------------------------------------------

_QUERY_EMBED_CACHE: Dict[Tuple[str, str], list] = {}
_QUERY_EMBED_LOCK = threading.Lock()
_QUERY_EMBED_MAX = 256


def _embed_query_cached(embeddings, query: str) -> list:
    """带缓存的查询向量化：命中缓存则跳过在线 embedding 调用。

    键 = (模型名, 查询文本)；容量有界（满则整体清空），避免内存无限增长。
    读取用 dict 的原子 get；写入在锁内检查容量并赋值（并发安全）。
    """
    key = (getattr(embeddings, "model", ""), query)
    hit = _QUERY_EMBED_CACHE.get(key)
    if hit is not None:
        return hit
    vec = embeddings.embed_query(query)
    with _QUERY_EMBED_LOCK:
        if len(_QUERY_EMBED_CACHE) >= _QUERY_EMBED_MAX:
            _QUERY_EMBED_CACHE.clear()
        _QUERY_EMBED_CACHE[key] = vec
    return vec


def clear_query_embed_cache() -> None:
    """清空查询向量缓存（重建索引/切换模型后可调用）。"""
    with _QUERY_EMBED_LOCK:
        _QUERY_EMBED_CACHE.clear()


# ---------------------------------------------------------------------------
# 便捷函数
# ---------------------------------------------------------------------------

# 缓存已加载的 Retriever（按 book_name），避免重复加载
_retriever_cache: Dict[str, Retriever] = {}
# 全局单实例锁（P0-1）：保证同一本书的 Retriever 只构建一次，
# 避免「预热线程 + 请求线程」冷启动并发双加载竞态导致的卡死。
_retriever_cache_lock = threading.Lock()


def _cache_key(content_type: str, book_name: str) -> str:
    """检索器缓存键：内容类型 + 书名（规则书/模组可能同名）。"""
    return f"{content_type}:{book_name}"


def get_retriever(config: RAGConfig, book_name: str,
                  content_type: str = ContentType.RULEBOOK) -> Retriever:
    """获取（或缓存）某本规则书/模组的检索器（线程安全，全局单实例）。"""
    key = _cache_key(content_type, book_name)
    with _retriever_cache_lock:
        retriever = _retriever_cache.get(key)
        if retriever is None:
            retriever = Retriever(config, book_name, content_type)
            _retriever_cache[key] = retriever
        return retriever


def clear_retriever_cache(book_name: Optional[str] = None,
                          content_type: str = ContentType.RULEBOOK) -> None:
    """清除缓存中的检索器。

    Args:
        book_name: 指定清除某本书；None 则全部清除。
        content_type: 内容类型（rulebook/module）。
        删除/重建某本规则书索引后，需清除其缓存，避免读到旧索引。
    """
    with _retriever_cache_lock:
        if book_name is None:
            _retriever_cache.clear()
        else:
            _retriever_cache.pop(_cache_key(content_type, book_name), None)
