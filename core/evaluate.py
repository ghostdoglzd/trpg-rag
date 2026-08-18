# -*- coding: utf-8 -*-
"""检索评测工具：基于标注测试集评估检索器效果。

指标：
  - recall_at_k (命中率): 期望结果出现在 top_k 的比例
  - mrr (平均倒数排名): 期望结果的排序质量（越靠前越高）
  - 分类别统计: 按 category 分别统计命中率，便于定位薄弱环节

用法：
    from core.evaluate import load_test_set, evaluate_retriever
    results = evaluate_retriever(retriever, test_set, top_k=5)
"""
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional


@dataclass
class QueryCase:
    """一条测试查询。"""
    query: str
    expected: List[str]           # 期望命中的子串
    category: str = "general"


@dataclass
class QueryResult:
    """单条查询的评测结果。"""
    query: str
    category: str
    hit: bool                     # 是否命中
    rank: int                     # 期望结果的最高排名（1-based），未命中为 -1
    top_chapter: str = ""         # top1 的章节（便于诊断）
    top_section: str = ""         # top1 的小节


@dataclass
class EvalSummary:
    """整体评测汇总。"""
    total: int
    hits: int
    recall_at_k: float
    mrr: float
    by_category: Dict[str, dict] = field(default_factory=dict)
    results: List[QueryResult] = field(default_factory=list)


def load_test_set(path: str) -> List[QueryCase]:
    """加载测试集 JSON。"""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"测试集不存在: {path}")
    data = json.loads(p.read_text(encoding="utf-8"))
    return [
        QueryCase(
            query=item["query"],
            expected=item.get("expected", []),
            category=item.get("category", "general"),
        )
        for item in data.get("queries", [])
    ]


def _get_text(item) -> str:
    """从检索结果项提取文本（兼容对象或字符串）。"""
    if isinstance(item, str):
        return item
    # RetrieveResult 对象
    return getattr(item, "text", str(item))


def _match(returned_items: List, expected: List[str]) -> Optional[int]:
    """判断期望子串是否在返回结果中命中，返回最高排名（1-based），未命中返回 None。"""
    for rank, item in enumerate(returned_items, start=1):
        text = _get_text(item)
        if any(exp in text for exp in expected):
            return rank
    return None


def evaluate_retriever(
    retrieve_fn: Callable[[str, dict], List[str]],
    test_set: List[QueryCase],
    top_k: int = 5,
) -> EvalSummary:
    """评测检索器。

    Args:
        retrieve_fn: 检索函数，接收 (query, kwargs)，返回文本列表（已排序）
        test_set: 测试集
        top_k: 取前 k 条结果判断

    Returns:
        EvalSummary 汇总
    """
    total = len(test_set)
    hits = 0
    mrr_sum = 0.0
    results: List[QueryResult] = []
    cat_stats: Dict[str, dict] = {}

    for case in test_set:
        # 调用检索器
        texts = retrieve_fn(case.query, {"top_k": top_k})
        if not texts:
            results.append(QueryResult(case.query, case.category, False, -1))
            continue

        rank = _match(texts, case.expected)
        hit = rank is not None
        hits += int(hit)
        if rank:
            mrr_sum += 1.0 / rank

        # top1 信息（诊断用）
        top1_chapter = getattr(texts[0], "chapter", "") or ""
        top1_section = getattr(texts[0], "section", "") or ""

        results.append(QueryResult(
            query=case.query,
            category=case.category,
            hit=hit,
            rank=rank if rank else -1,
            top_chapter=top1_chapter,
            top_section=top1_section,
        ))

        # 分类别统计
        st = cat_stats.setdefault(case.category, {"total": 0, "hits": 0})
        st["total"] += 1
        st["hits"] += int(hit)

    by_category = {
        cat: {
            "total": st["total"],
            "hits": st["hits"],
            "recall_at_k": st["hits"] / st["total"] if st["total"] else 0.0,
        }
        for cat, st in cat_stats.items()
    }

    return EvalSummary(
        total=total,
        hits=hits,
        recall_at_k=hits / total if total else 0.0,
        mrr=mrr_sum / total if total else 0.0,
        by_category=by_category,
        results=results,
    )


def print_summary(summary: EvalSummary) -> None:
    """打印评测汇总。"""
    print("=" * 60)
    print(f"评测结果: 命中 {summary.hits}/{summary.total}")
    print(f"  Recall@{'k'}: {summary.recall_at_k:.1%}")
    print(f"  MRR: {summary.mrr:.3f}")
    print("\n分类别命中率:")
    for cat, st in summary.by_category.items():
        print(f"  {cat}: {st['hits']}/{st['total']} ({st['recall_at_k']:.0%})")
    print("\n未命中明细:")
    for r in summary.results:
        if not r.hit:
            print(f"  ✗ [{r.category}] {r.query}")
            print(f"      top1 -> {r.top_chapter}>{r.top_section}")
