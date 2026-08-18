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
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from config import RAGConfig, RetrievalConfig
from core.indexer import (
    BM25Index, _build_embeddings, _to_float32, to_safe_dir_name,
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

    def to_dict(self) -> dict:
        return {
            "text": self.text,
            "page": self.page,
            "chapter": self.chapter,
            "section": self.section,
            "score": round(self.score, 4),
            "chunk_id": self.chunk_id,
            "parent_text": self.parent_text,
        }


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

class Retriever:
    """混合检索器：加载某本规则书的索引，提供检索接口。"""

    def __init__(self, config: RAGConfig, book_name: str):
        self.config = config
        self.book_name = book_name
        self._load()

    def _load(self):
        """加载 FAISS 索引、chunk 记录、BM25 索引。"""
        import faiss

        book_dir = Path(self.config.index_dir) / to_safe_dir_name(self.book_name)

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

    @property
    def embeddings(self):
        if self._embeddings is None:
            self._embeddings = _build_embeddings(self.config.embed)
        return self._embeddings

    @property
    def reranker(self):
        if self._reranker is None:
            self._reranker = Reranker(self.config)
        return self._reranker

    # ---- 向量检索 ----
    def _vector_search(self, query: str, top_k: int) -> List[Tuple[str, float]]:
        import faiss
        qv = _to_float32([self.embeddings.embed_query(query)])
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

    # ---- 混合检索（核心入口）----
    def retrieve(
        self,
        query: str,
        top_k: Optional[int] = None,
        mode: str = "rule",
    ) -> List[RetrieveResult]:
        """混合检索。

        Args:
            query: 查询文本
            top_k: 返回条数（默认取配置）
            mode: 查询模式（rule/judge/quote/narrative），当前主要用于扩展

        Returns:
            List[RetrieveResult] 按融合分数降序
        """
        rc: RetrievalConfig = self.config.retrieval
        top_k = top_k or rc.top_k

        # 查询特征检测 → 动态权重
        weights = detect_query_type(query)
        bm25_w = weights["bm25_weight"]
        vector_w = weights["vector_weight"]

        # 两路检索（粗召回，数量给 Reranker 留余地）
        recall = rc.rerank_candidates if rc.use_rerank else top_k * 2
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
            if (rec := self.record_by_id.get(cid)) and not rec.get("is_parent")
        ]

        # 术语命中的 chunk 若不在候选里，追加进去（作为强信号）
        seen = {cid for cid, _ in child_cands}
        for cid in term_chunk_ids:
            if cid not in seen and cid in self.record_by_id:
                rec = self.record_by_id[cid]
                if not rec.get("is_parent"):
                    child_cands.append((cid, rec))
                    seen.add(cid)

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
            ))
        return results

    def retrieve_dicts(self, query: str, top_k: Optional[int] = None,
                       mode: str = "rule") -> List[dict]:
        """返回 dict 列表（供接口层序列化）。"""
        return [r.to_dict() for r in self.retrieve(query, top_k, mode)]


# ---------------------------------------------------------------------------
# 便捷函数
# ---------------------------------------------------------------------------

# 缓存已加载的 Retriever（按 book_name），避免重复加载
_retriever_cache: Dict[str, Retriever] = {}


def get_retriever(config: RAGConfig, book_name: str) -> Retriever:
    """获取（或缓存）某本规则书的检索器。"""
    key = book_name
    if key not in _retriever_cache:
        _retriever_cache[key] = Retriever(config, book_name)
    return _retriever_cache[key]


def clear_retriever_cache(book_name: Optional[str] = None) -> None:
    """清除缓存中的检索器。

    Args:
        book_name: 指定清除某本书；None 则全部清除。
        删除/重建某本规则书索引后，需清除其缓存，避免读到旧索引。
    """
    if book_name is None:
        _retriever_cache.clear()
    else:
        _retriever_cache.pop(book_name, None)
