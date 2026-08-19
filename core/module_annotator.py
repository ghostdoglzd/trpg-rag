# -*- coding: utf-8 -*-
"""模组标注接口：把自动解析的 ModuleBook 落盘为 JSON，并供 GM/LLM 审阅标注。

职责边界：
  - 本项目负责「数据库生成」：自动解析 → 人工/LLM 补全标注 → 序列化入库。
  - 核心接口 ModuleAnnotator 暴露每个 chunk 的**视角（audience）与解锁条件
    （conditions）**，让 GM（或 LLM 扮演的 GM）在准备阶段决定：
      * 该 chunk 是否可暴露给玩家（expose_to_player → 决定 audience）
      * 需要什么条件才可披露（多级披露 conditions）
  - 运行时的 GameState / 进度维护不属于本项目（由调用方负责）。

工作流：
  1. parse_module() 自动解析 → ModuleBook（annotated=False）
  2. ModuleAnnotator 审阅：逐个 chunk 决定曝光范围/条件（人工 CLI 或 LLM 辅助）
  3. save() 持久化标注结果 → module_chunker 入库
"""
import json
from dataclasses import asdict, dataclass, field, is_dataclass
from pathlib import Path
from typing import Dict, List, Optional

from core.module_model import (
    Condition, DisclosureLevel, ModuleBook, ModuleChunk, Scene, VisitInfo,
)


# ---------------------------------------------------------------------------
# 标注结果模型
# ---------------------------------------------------------------------------

@dataclass
class Annotation:
    """GM/LLM 对单个 chunk 的标注决策（独立于解析结果的标注层）。

    核心决策是 expose_to_player：决定该块是否可暴露给玩家。
      - expose_to_player=True  → audience 设为 all（可给玩家/主持人）
      - expose_to_player=False → audience 设为 主持人（GM 专用，玩家不可见）
    conditions 为该块的解锁条件（多级披露），空表示无条件可见。
    """
    chunk_id: str = ""
    expose_to_player: bool = True     # 是否可暴露给玩家
    audience: str = ""                # 最终视角（由 expose 推导，可手动覆盖）
    conditions: List[dict] = field(default_factory=list)  # 正式解锁条件
    note: str = ""                    # GM 备注

    def effective_audience(self, default: str = "all") -> str:
        """由曝光决策推导有效视角：不可暴露 → 主持人专用。"""
        if self.audience:
            return self.audience
        return "all" if self.expose_to_player else "主持人"


# ---------------------------------------------------------------------------
# 序列化（dataclass ↔ dict）
# ---------------------------------------------------------------------------

def _strip_level_suffix(chunk_id: str) -> str:
    """去掉 chunk id 的披露级后缀（_L<n>），返回基 id。

    如 "SCENES-05_C01_L1" → "SCENES-05_C01"。
    标注接口存基 id，而 chunks.json 里是带后缀的 id，需要据此对齐。
    """
    import re as _re
    return _re.sub(r"_L\d+$", "", chunk_id)


def _to_dict(obj):
    """dataclass → dict（递归处理嵌套 dataclass）。"""
    if is_dataclass(obj):
        return {k: _to_dict(v) for k, v in asdict(obj).items()}
    if isinstance(obj, dict):
        return {k: _to_dict(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_dict(v) for v in obj]
    return obj


def _from_dict(cls, d: dict):
    """dict → dataclass（按字段递归构造）。"""
    if d is None:
        return None
    kwargs = {}
    for f in cls.__dataclass_fields__.values():  # type: ignore[attr-defined]
        if f.name in d:
            kwargs[f.name] = d[f.name]
    return cls(**kwargs)


def module_to_dict(book: ModuleBook) -> dict:
    """ModuleBook → 可序列化 dict。"""
    return {
        "source": book.source,
        "title": book.title,
        "author": book.author,
        "stages": book.stages,
        "annotated": book.annotated,
        "scenes": [_to_dict(s) for s in book.scenes],
        "chunks": [_to_dict(c) for c in book.chunks],
        "npcs": book.npcs,
    }


def module_from_dict(d: dict) -> ModuleBook:
    """dict → ModuleBook。"""
    scenes = []
    for s in d.get("scenes", []):
        visits = [_from_dict(VisitInfo, v) for v in s.get("visits", [])]
        scenes.append(Scene(
            id=s.get("id", ""), label=s.get("label", ""),
            stage=s.get("stage", ""), location_text=s.get("location_text", ""),
            sequence=s.get("sequence", 0), visits=visits,
        ))
    chunks = []
    for c in d.get("chunks", []):
        levels = []
        for lv in c.get("disclosure_levels", []):
            conds = [_from_dict(Condition, cc) for cc in lv.get("conditions", [])]
            levels.append(DisclosureLevel(
                level=lv.get("level", 1), conditions=conds,
                text=lv.get("text", ""),
            ))
        chunks.append(ModuleChunk(
            id=c.get("id", ""), text=c.get("text", ""), page=c.get("page", 0),
            scene_id=c.get("scene_id", ""), scene_label=c.get("scene_label", ""),
            stage=c.get("stage", ""), audience=c.get("audience", ""),
            block_type=c.get("block_type", "narrative"),
            sequence=c.get("sequence", 0), location_text=c.get("location_text", ""),
            npc_ids=c.get("npc_ids", []), disclosure_levels=levels,
        ))
    return ModuleBook(
        source=d.get("source", ""), title=d.get("title", ""),
        author=d.get("author", ""), stages=d.get("stages", []),
        scenes=scenes, chunks=chunks, npcs=d.get("npcs", []),
        annotated=d.get("annotated", False),
    )


def save_module(book: ModuleBook, path: str) -> Path:
    """ModuleBook → JSON 落盘（供 module_chunker 入库）。"""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(
        json.dumps(module_to_dict(book), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return p


def load_module(path: str) -> ModuleBook:
    """JSON → ModuleBook。"""
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    return module_from_dict(d)


# ---------------------------------------------------------------------------
# 标注接口
# ---------------------------------------------------------------------------

def set_chunk_disclosure(
    book: ModuleBook,
    chunk_id: str,
    levels: List[DisclosureLevel],
) -> bool:
    """为指定 chunk 设置多级披露（覆盖式，供 GM 补全）。

    Args:
        book: ModuleBook
        chunk_id: 目标 chunk 的 id
        levels: 披露层级列表（每级含自己的 conditions）
    """
    for c in book.chunks:
        if c.id == chunk_id:
            c.disclosure_levels = levels
            c.text = levels[0].text if levels else c.text
            book.annotated = True
            return True
    return False


def add_condition_to_level(
    book: ModuleBook,
    chunk_id: str,
    level: int,
    condition: Condition,
) -> bool:
    """给指定 chunk 的某披露层级追加一个条件。"""
    for c in book.chunks:
        if c.id == chunk_id:
            for lv in c.disclosure_levels:
                if lv.level == level:
                    lv.conditions.append(condition)
                    book.annotated = True
                    return True
    return False


def list_unannotated(book: ModuleBook) -> List[ModuleChunk]:
    """列出「尚无有效多级披露条件」的 chunk，供 GM 审阅。"""
    return [c for c in book.chunks if not _has_meaningful_conditions(c)]


def _has_meaningful_conditions(c: ModuleChunk) -> bool:
    return any(lv.conditions for lv in c.disclosure_levels)


# ---------------------------------------------------------------------------
# LLM 辅助标注（LLM 作为 GM 审阅自动解析结果）
# ---------------------------------------------------------------------------

_ANNOTATE_PROMPT = """你是 TRPG 模组的审阅 GM。下面是从模组《{title}》自动解析出的一个信息块。
请判断：这块信息是否需要「多级披露」——即玩家需要满足某些条件（检定成功/做出某动作）才能获得更完整的信息。

【信息块】
场景：{scene}（{stage}）
类型：{block_type}
文本：
{text}

请输出 JSON（不要多余文字）：
{{
  "needs_multistage": true/false,
  "levels": [
    {{"level": 1, "conditions": [], "text": "无条件即可看到的部分"}},
    {{"level": 2, "conditions": [{{"id": "check_侦查", "type": "check", "desc": "侦查成功", "skill": "侦查", "required_result": "success"}}], "text": "侦查成功后才看到的部分"}}
  ]
}}
规则：
- 如果整块信息对玩家无条件可见，needs_multistage=false，levels 只有 level 1 且 conditions 为空。
- 如果有"检定成功才看到""找到某物才发现"等，拆成多级：level1 给线索，level2+ 给真相。
- conditions.id 用英文/拼音唯一标识。
"""


def llm_annotate_block(
    chunk: ModuleChunk,
    llm_cfg,
    title: str = "",
) -> dict:
    """用 LLM（GM 视角）为单个 chunk 生成多级披露建议。

    返回 dict（见 prompt 的 JSON schema），由调用方审阅后 set_chunk_disclosure。
    """
    from langchain_openai import ChatOpenAI

    llm = ChatOpenAI(
        model=llm_cfg.model, api_key=llm_cfg.api_key,
        base_url=llm_cfg.base_url, temperature=0,
    )
    prompt = _ANNOTATE_PROMPT.format(
        title=title, scene=chunk.scene_label, stage=chunk.stage,
        block_type=chunk.block_type, text=chunk.text[:1500],
    )
    resp = llm.invoke(prompt)
    content = resp.content.strip()
    # 去掉可能的 markdown 围栏
    content = content.strip("`")
    if content.startswith("json"):
        content = content[4:].strip()
    return json.loads(content)


# ---------------------------------------------------------------------------
# ModuleAnnotator：可被程序调用的标注接口
# ---------------------------------------------------------------------------

def _cond_to_view(cond) -> dict:
    """Condition → 可展示 dict（含完整字段，供 GM 审阅/采纳）。"""
    return {
        "id": cond.id, "type": cond.type, "desc": cond.desc,
        "skill": cond.skill, "required_result": cond.required_result,
        "target": cond.target,
    }


def _chunk_to_view(c: ModuleChunk) -> dict:
    """chunk → 可审阅的视图（含当前视角/条件/块类型/文本预览）。"""
    lv1 = c.disclosure_levels[0] if c.disclosure_levels else None
    conds = [_cond_to_view(x) for x in (lv1.conditions if lv1 else [])]
    # 已标注的条件（含 GM 采纳/正式标注）
    annotated = lv1.conditions if lv1 else []
    formal = [x for x in annotated if not x.id.startswith("auto_")]
    auto = [x for x in annotated if x.id.startswith("auto_")]
    return {
        "id": c.id,
        "scene": c.scene_label,
        "stage": c.stage,
        "audience": c.audience,
        "block_type": c.block_type,
        "sequence": c.sequence,
        "location_text": c.location_text,
        "text": c.text,
        "conditions": [_cond_to_view(x) for x in formal],  # 已生效的正式条件
        "auto_conditions": [_cond_to_view(x) for x in auto],  # 自动抽取（建议，待采纳）
        "has_formal_conditions": bool(formal),
    }


class ModuleAnnotator:
    """模组标注接口：暴露每个 chunk 的视角/条件，供 GM/LLM 在准备阶段决策。

    标注结果独立于自动解析结果存储（annotation 层），不破坏原始解析，
    可安全地重复加载、审阅、回写。
    """

    def __init__(self, book: ModuleBook):
        self.book = book
        self._annotations: Dict[str, Annotation] = {}

    # ---- 审阅：暴露每个 chunk 的视角/条件 ----
    def list_chunks(self, scene_id: Optional[str] = None,
                    block_type: Optional[str] = None) -> List[dict]:
        """列出可审阅的 chunk（含当前视角、条件、文本），可按场景/类型过滤。"""
        views = []
        for c in self.book.chunks:
            if scene_id and c.scene_id != scene_id:
                continue
            if block_type and c.block_type != block_type:
                continue
            views.append(_chunk_to_view(c))
        return views

    def get_chunk(self, chunk_id: str) -> Optional[dict]:
        """获取单个 chunk 的审阅视图（id 可带 _L<n> 后缀，自动归一）。"""
        base = _strip_level_suffix(chunk_id)
        for c in self.book.chunks:
            if c.id == base:
                return _chunk_to_view(c)
        return None

    def stats(self) -> dict:
        """标注进度统计。"""
        annotated = len(self._annotations)
        return {
            "total": len(self.book.chunks),
            "annotated": annotated,
            "pending": len(self.book.chunks) - annotated,
        }

    def list_annotated_ids(self) -> set:
        """返回已标注的 chunk id 集合。"""
        return set(self._annotations.keys())

    # ---- 决策：GM 决定曝光范围/条件 ----
    def decide(self, chunk_id: str, expose_to_player: Optional[bool] = None,
               audience: Optional[str] = None,
               conditions: Optional[List[Condition]] = None,
               note: Optional[str] = None) -> bool:
        """记录/更新对某个 chunk 的决策。

        Args:
            chunk_id: 目标 chunk id（可带 _L<n> 披露级后缀，自动归一为基 id；
                如 SCENES-05_C01_L1 → SCENES-05_C01，兼容检索结果返回的 id）
            expose_to_player: 是否可暴露给玩家（None=不改变）
            audience: 显式视角（None=由 expose 推导）
            conditions: 正式解锁条件（None=不改变）
            note: GM 备注
        """
        # 统一归一为基 id：标注按块记录，不按披露级。解决 1.2 检索/标注 id 不一致。
        chunk_id = _strip_level_suffix(chunk_id)
        if not any(c.id == chunk_id for c in self.book.chunks):
            return False
        ann = self._annotations.get(chunk_id) or Annotation(chunk_id=chunk_id)
        if expose_to_player is not None:
            ann.expose_to_player = expose_to_player
            ann.audience = audience or ""  # 覆盖后由 effective_audience 推导
        if audience is not None:
            ann.audience = audience
        if conditions is not None:
            ann.conditions = [{"id": x.id, "type": x.type, "desc": x.desc,
                               "skill": x.skill,
                               "required_result": x.required_result,
                               "target": x.target} for x in conditions]
        if note is not None:
            ann.note = note
        self._annotations[chunk_id] = ann
        return True

    def get_annotation(self, chunk_id: str) -> Optional[Annotation]:
        """查询某 chunk 的当前标注（id 可带 _L<n> 后缀，自动归一）。"""
        return self._annotations.get(_strip_level_suffix(chunk_id))

    def adopt_auto_conditions(self, chunk_id: str) -> bool:
        """把某 chunk 的自动抽取条件（auto_ 前缀）采纳为正式生效条件。

        3.1 修复：让条件披露机制真正生效。自动条件虽不可靠，但可作为
        GM 审阅的「候选」，一键转正后即可参与防剧透过滤。

        Args:
            chunk_id: 目标 chunk id（可带 _L<n> 后缀，自动归一）。

        Returns:
            是否成功采纳（存在 auto_ 条件才返回 True）。
        """
        base = _strip_level_suffix(chunk_id)
        chunk = next((c for c in self.book.chunks if c.id == base), None)
        if chunk is None:
            return False
        lv1 = chunk.disclosure_levels[0] if chunk.disclosure_levels else None
        if lv1 is None:
            return False
        auto = [x for x in lv1.conditions if x.id.startswith("auto_")]
        if not auto:
            return False
        # 去 auto_ 前缀，作为正式条件采纳（skill 已抽取，保留）
        formal = []
        for i, x in enumerate(auto, start=1):
            x.id = x.id.replace("auto_", f"c{i}_")
            formal.append(x)
        lv1.conditions = formal
        self.book.annotated = True
        # 记录到标注层，供持久化
        ann = self._annotations.get(base) or Annotation(chunk_id=base)
        ann.conditions = [{"id": x.id, "type": x.type, "desc": x.desc,
                           "skill": x.skill, "required_result": x.required_result,
                           "target": x.target} for x in formal]
        self._annotations[base] = ann
        return True

    def decide_batch(self, decisions: List[dict]) -> Dict[str, bool]:
        """批量决策（供其他程序一次提交多个 chunk 的决策）。

        Args:
            decisions: [{"chunk_id", "expose_to_player", "audience",
                         "conditions", "note"}, ...]

        Returns:
            {chunk_id: 是否成功}
        """
        results = {}
        for d in decisions:
            cid = d.get("chunk_id")
            conds = [Condition(**x) for x in d.get("conditions", [])]
            results[cid] = self.decide(
                cid,
                expose_to_player=d.get("expose_to_player"),
                audience=d.get("audience"),
                conditions=conds or None,
                note=d.get("note"),
            )
        return results

    # ---- 应用：把标注结果写回 book 的 chunks（audience/conditions）----
    def apply_to_records(self, records: List[dict]) -> int:
        """把标注结果直接 patch 到已构建索引的 chunk 记录（不重新 embedding）。

        方案B核心：向量（embedding）只由 chunk 的 text 生成，与 meta 无关；
        而过滤（VisibilityFilter.is_visible）只读 meta。因此标注后只需就地
        修改 records 的 meta，无需重建索引即可让防剧透立即生效。

        匹配规则（解决 chunk_id 不一致问题）：
          - annotator 存的是基 id（如 SCENES-05_C01）
          - chunks.json 存的是带披露级后缀的 id（如 SCENES-05_C01_L1）
          - 按去掉 "_L<n>" 后缀的基 id 匹配，把所有级（L1/L2...）一起 patch

        Args:
            records: 索引 chunks.json 的记录列表（就地修改，并返回应用数）。

        Returns: 被 patch 的记录数。
        """
        applied = 0
        for rec in records:
            if rec.get("is_parent"):
                continue
            rec_id = rec.get("id", "")
            base_id = _strip_level_suffix(rec_id)
            ann = self._annotations.get(base_id)
            if ann is None:
                continue
            meta = rec.setdefault("meta", {})
            meta["audience"] = ann.effective_audience(meta.get("audience", "all"))
            # 正式解锁条件（覆盖式：GM 标注的条件即最终生效条件）
            formal = [c for c in ann.conditions if not c.get("id", "").startswith("auto_")]
            meta["conditions"] = formal
            applied += 1
        if applied:
            self.book.annotated = True
        return applied

    def apply_to_book(self) -> int:
        """把标注结果应用到 book 的 chunks（覆盖 audience / disclosure_levels）。

        Returns: 应用的 chunk 数。
        """
        applied = 0
        for c in self.book.chunks:
            ann = self._annotations.get(c.id)
            if not ann:
                continue
            # 视角
            c.audience = ann.effective_audience(c.audience)
            # 解锁条件：替换为 GM 正式标注的条件（空则无条件）
            conds = [Condition(**x) for x in ann.conditions]
            if c.disclosure_levels:
                c.disclosure_levels[0].conditions = conds
                c.disclosure_levels[0].text = c.text
            else:
                c.disclosure_levels = [DisclosureLevel(level=1, conditions=conds,
                                                       text=c.text)]
            applied += 1
        if applied:
            self.book.annotated = True
        return applied

    # ---- 持久化 ----
    def save(self, path: str) -> Path:
        """把标注结果落盘为 JSON（独立于解析结果的标注文件）。"""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "book": self.book.title,
            "annotations": {
                cid: {
                    "expose_to_player": a.expose_to_player,
                    "audience": a.audience,
                    "conditions": a.conditions,
                    "note": a.note,
                }
                for cid, a in self._annotations.items()
            },
        }
        p.write_text(json.dumps(data, ensure_ascii=False, indent=2),
                     encoding="utf-8")
        return p

    def load(self, path: str) -> int:
        """从标注文件加载标注结果。

        Returns: 加载的标注条数。
        """
        p = Path(path)
        if not p.exists():
            return 0
        data = json.loads(p.read_text(encoding="utf-8"))
        for cid, a in data.get("annotations", {}).items():
            self._annotations[cid] = Annotation(
                chunk_id=cid,
                expose_to_player=a.get("expose_to_player", True),
                audience=a.get("audience", ""),
                conditions=a.get("conditions", []),
                note=a.get("note", ""),
            )
        return len(self._annotations)


# ---------------------------------------------------------------------------
# CLI：解析 + 落盘 + 列出待标注块
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from core.module_parser import parse_module

    pdf = sys.argv[1] if len(sys.argv) > 1 \
        else "data/modules/多索雷斯狂欢节pro/多索雷斯狂欢节pro.pdf"
    out = sys.argv[2] if len(sys.argv) > 2 else "data/modules/_parsed/module.json"

    book = parse_module(pdf)
    save_module(book, out)
    print(f"已解析 {book.title}: {len(book.scenes)} 场景, {len(book.chunks)} 块")
    print(f"已保存到 {out}")

    unannotated = list_unannotated(book)
    print(f"待标注块: {len(unannotated)}")
    for c in unannotated[:10]:
        print(f"  [{c.id}|{c.scene_label}|{c.block_type}] {c.text[:30]}...")
