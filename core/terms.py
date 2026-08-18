# -*- coding: utf-8 -*-
"""专有名词（术语）提取与术语索引。

提取策略（L1 + L2 + L3 三级流水线）：
  L1 结构提取（零成本，最高准确）：从小节标题 section 提取作者标注的术语。
  L2 启发式召回（低成本）：从正文用模式/统计召回候选词。
  L3 LLM 判定（可选，高准确）：用 DeepSeek 对候选词批量分类，剔除普通词。

构建后得到「术语 -> 文档」倒排索引，查询命中术语时作为确定性信号。

用法：
    from core.terms import TermIndex
    idx = TermIndex.build(records, llm_judge=True)   # 建术语索引
    idx.save(path)
    idx.search(query)
"""
import json
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

from config import LLMConfig


# ---------------------------------------------------------------------------
# 数据结构
# ---------------------------------------------------------------------------

@dataclass
class TermEntry:
    """一个术语及其关联文档。"""
    term: str
    chunk_ids: List[str]
    frequency: int = 0          # 出现次数
    category: str = "general"   # 技能/法术/怪物/属性/规则/其他
    source: str = ""            # section/recall/llm


@dataclass
class TermIndex:
    """术语 -> 文档 倒排索引。"""
    terms: Dict[str, TermEntry] = field(default_factory=dict)

    # ---- 查询 ----
    def search(self, query: str, top_k: int = 5) -> List[Tuple[str, TermEntry]]:
        """查询命中哪些术语，返回 [(命中词, entry)] 按频率降序。"""
        hits = [(t, e) for t, e in self.terms.items() if t in query]
        hits.sort(key=lambda x: -x[1].frequency)
        return hits[:top_k]

    def contains_any(self, query: str) -> bool:
        return any(term in query for term in self.terms)

    def matched_chunk_ids(self, query: str, top_k: int = 5) -> List[str]:
        """查询命中术语后返回关联 chunk（术语频率加权）。"""
        hits = self.search(query, top_k)
        if not hits:
            return []
        scored: Dict[str, float] = {}
        for term, entry in hits:
            for cid in entry.chunk_ids:
                scored[cid] = scored.get(cid, 0.0) + entry.frequency
        ranked = sorted(scored.items(), key=lambda x: -x[1])
        return [cid for cid, _ in ranked]

    # ---- 持久化 ----
    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        data = {
            term: {
                "chunk_ids": e.chunk_ids,
                "frequency": e.frequency,
                "category": e.category,
                "source": e.source,
            }
            for term, e in self.terms.items()
        }
        path.write_text(json.dumps(data, ensure_ascii=False, indent=2),
                        encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> Optional["TermIndex"]:
        if not path.exists():
            return None
        data = json.loads(path.read_text(encoding="utf-8"))
        terms = {
            term: TermEntry(
                term=term,
                chunk_ids=e["chunk_ids"],
                frequency=e["frequency"],
                category=e.get("category", "general"),
                source=e.get("source", ""),
            )
            for term, e in data.items()
        }
        return cls(terms=terms)

    @property
    def size(self) -> int:
        return len(self.terms)


# ---------------------------------------------------------------------------
# L1：结构提取（小节标题）
# ---------------------------------------------------------------------------

def _extract_from_section(section: str) -> List[str]:
    """从小节标题提取术语（作者标注，高置信度）。"""
    if not section:
        return []
    cleaned = re.sub(r"^\d+\.\d+\s*", "", section)   # 去编号
    cleaned = cleaned.split("：")[0].split(":")[0]     # 去冒号说明
    cleaned = cleaned.strip("（）() ")
    # 过滤明显非术语
    if 2 <= len(cleaned) <= 16 and _looks_like_term(cleaned):
        return [cleaned]
    return []


# ---------------------------------------------------------------------------
# L2：启发式召回
# ---------------------------------------------------------------------------

# 括号词：克苏鲁神话（Cthulhu Mythos）
_PAREN_PAT = re.compile(r"([\u4e00-\u9fff]{2,10})[（(][^（）()]{1,20}[）)]")
# 带类型后缀
_SUFFIX_PAT = re.compile(
    r"([\u4e00-\u9fff]{2,10}(?:技能|法术|术|怪物|生物|神|仪式|诅咒|典籍|"
    r"骰|检定|属性|魔法|书))"
)
# 普通停用词（避免误判）
_STOPWORDS = {
    "一个", "一些", "这个", "那个", "他们", "你们", "我们", "调查员", "守秘人",
    "玩家", "游戏", "规则", "技能", "法术", "怪物", "属性", "进行", "可以",
    "时候", "如果", "因为", "所以", "但是", "作为", "通过", "使用", "获得",
    "可能", "需要", "得到", "失去", "增加", "减少", "例如", "比如", "这样",
    "那么", "这个", "现在", "所有", "部分", "不同", "相同", "重要", "一些",
}

# 类型后缀 -> 类别 映射（用于分类）
_CATEGORY_HINTS = {
    "技能": "技能", "检定": "规则", "法术": "法术", "术": "法术",
    "怪物": "怪物", "生物": "怪物", "神": "怪物", "仪式": "法术",
    "诅咒": "法术", "典籍": "规则", "魔法": "法术", "骰": "规则",
    "属性": "属性", "书": "规则",
}


def _looks_like_term(word: str) -> bool:
    """启发式判断是否像术语（用于 L1/L2 过滤）。"""
    if word in _STOPWORDS or len(word) < 2:
        return False
    # 不含明显动词/虚词
    if any(v in word for v in ("进行", "可以", "获得", "使用", "需要")):
        return False
    return True


def _extract_from_text(text: str) -> List[Tuple[str, str]]:
    """从正文召回候选术语，返回 [(词, 类别猜测)]。"""
    cands = []
    for m in _PAREN_PAT.finditer(text):
        t = m.group(1)
        if _looks_like_term(t):
            cands.append((t, "general"))
    for m in _SUFFIX_PAT.finditer(text):
        t = m.group(1)
        if _looks_like_term(t):
            cat = _CATEGORY_HINTS.get(t[-2:], _CATEGORY_HINTS.get(t[-1:], "general"))
            cands.append((t, cat))
    return cands


# ---------------------------------------------------------------------------
# L3：LLM 判定（DeepSeek）
# ---------------------------------------------------------------------------

_LLM_PROMPT = """你是 TRPG 规则书的术语提取器。下面是一个规则书里出现的候选词列表。
请判断每个词是否为「专有术语」，并归类。
专有术语包括：技能名、法术名、怪物名、属性名、专有规则名。
普通动词、常见名词、连接词不算。

只输出 JSON 数组，格式：[{{"term": "词", "keep": true/false, "category": "技能|法术|怪物|属性|规则|其他"}}]
不要输出任何其他内容。

候选词列表：
{candidates}
"""


def llm_judge_candidates(
    candidates: List[str],
    llm_cfg: LLMConfig,
    batch_size: int = 50,
) -> Dict[str, Tuple[bool, str]]:
    """用 DeepSeek 批量判定候选词，返回 {词: (是否保留, 类别)}。"""
    from langchain_openai import ChatOpenAI

    llm = ChatOpenAI(
        model=llm_cfg.model,
        api_key=llm_cfg.api_key,
        base_url=llm_cfg.base_url,
        temperature=0,
    )

    result: Dict[str, Tuple[bool, str]] = {}
    for i in range(0, len(candidates), batch_size):
        batch = candidates[i:i + batch_size]
        prompt = _LLM_PROMPT.format(candidates="\n".join(batch))
        try:
            resp = llm.invoke(prompt)
            content = resp.content.strip()
            # 提取 JSON 数组
            import json as _json
            # 去掉可能的 markdown 围栏
            content = content.strip("`")
            if content.startswith("json"):
                content = content[4:].strip()
            data = _json.loads(content)
            for item in data:
                term = item.get("term", "")
                if term:
                    result[term] = (bool(item.get("keep", False)),
                                    item.get("category", "其他"))
        except Exception as e:
            print(f"[术语LLM] 批量判定失败: {e}")
            # 失败时保守处理：全部保留，类别 general
            for term in batch:
                result.setdefault(term, (True, "general"))
    return result


# ---------------------------------------------------------------------------
# 主构建入口
# ---------------------------------------------------------------------------

def build_term_index(
    records: List[dict],
    llm_cfg: Optional[LLMConfig] = None,
    min_freq: int = 1,
) -> TermIndex:
    """构建术语索引。

    Args:
        records: chunks.json 条目列表
        llm_cfg: LLM 配置（提供则启用 L3 LLM 判定；None 则只用 L1+L2）
        min_freq: 术语最少出现次数

    Returns:
        TermIndex
    """
    idx = TermIndex()
    candidates: Dict[str, Set[str]] = {}   # term -> chunk_ids
    freq: Counter = Counter()

    # ---- L1: 小节结构 ----
    for rec in records:
        cid = rec["id"]
        section = rec.get("section", "")
        for term in _extract_from_section(section):
            candidates.setdefault(term, set()).add(cid)
            freq[term] += 1

    # ---- L2: 正文启发式召回 ----
    for rec in records:
        cid = rec["id"]
        for term, _ in _extract_from_text(rec["text"]):
            candidates.setdefault(term, set()).add(cid)
            freq[term] += 1

    # ---- L3: LLM 判定（对 L2 召回的候选）----
    llm_decision: Dict[str, Tuple[bool, str]] = {}
    if llm_cfg and llm_cfg.api_key:
        # 只对正文召回的候选做 LLM 判定（L1 结构术语已高置信，直接保留）
        recall_terms = list(candidates.keys())
        if recall_terms:
            llm_decision = llm_judge_candidates(recall_terms, llm_cfg)

    # ---- 组装 ----
    for term, cids in candidates.items():
        if len(term) < 2 or term in _STOPWORDS:
            continue
        if freq[term] < min_freq:
            continue
        # 分类决定：优先 LLM，其次来源猜测，最后 general
        category = "general"
        source = "auto"
        if term in llm_decision:
            keep, cat = llm_decision[term]
            if not keep:
                continue
            category = cat if cat != "其他" else "general"
            source = "llm"
        # 若是小节标题来的，标为 section 来源
        if any(term in _extract_from_section(r.get("section", ""))
               for r in records if r.get("section")):
            source = "section"

        idx.terms[term] = TermEntry(
            term=term,
            chunk_ids=sorted(cids),
            frequency=freq[term],
            category=category,
            source=source,
        )
    return idx
