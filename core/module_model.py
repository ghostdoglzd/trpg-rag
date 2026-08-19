# -*- coding: utf-8 -*-
"""模组结构化数据模型。

模组与规则书的信息本质不同（叙事性 + 指令性 + 顺序性），因此需要
一套独立于「规则书章节-小节」的数据模型。

核心设计（对应需求）：
  - scene / location_text : 以「场景」为细粒度锚点，而非模组章节。
    一个模组章节内场景可多次切换；同一地点可多次进入（visits），
    不同次访问可披露的信息不同。
  - disclosure_levels      : 多级披露。同一条情报分多个层级逐级解锁，
    每级带自己的触发条件（如「侦查成功」「拆开信件」）。
  - VisibilityFilter       : 调用方（GM 应用）传入的可见性过滤器。
    本项目只负责「按给定条件过滤」，不维护任何运行时游戏状态。

边界：
  - 本项目（TRPG-RAG）只负责「数据库生成 + 检索过滤」。
  - GameState / 进度推进 / 分支决策 / 玩家记忆 属于调用方，不在本模型内。
"""
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set


# ---------------------------------------------------------------------------
# 静态元数据（数据库生成时确定，不随游戏变化）
# ---------------------------------------------------------------------------

@dataclass
class Condition:
    """一个信息解锁条件（TRPG 中最常见的「做了某动作/检定成功」）。"""
    id: str                         # 唯一 id，如 "check_侦查_舞台后"
    type: str = "check"             # check（检定）/ action（动作）
    desc: str = ""                  # 人类可读描述，如 "侦查成功"
    skill: str = ""                 # 关联技能，如 "侦查"（type=check 时）
    required_result: str = ""       # success/fail/...（type=check 时）
    target: str = ""                # 动作对象，如 "ICET印章"（type=action 时）


@dataclass
class DisclosureLevel:
    """一个披露层级：满足其 conditions 后解锁该级文本。"""
    level: int = 1                  # 从 1 起递增；level N 需满足 1..N 全部条件
    conditions: List[Condition] = field(default_factory=list)
    text: str = ""                  # 该级文本（详细度可逐级递增）


@dataclass
class VisitInfo:
    """同一场景的一次进入记录（第几次到某地）。"""
    visit_no: int = 1
    text: str = ""                  # 本次进入时披露的文本
    conditions: List[Condition] = field(default_factory=list)  # 本次进入的额外条件


@dataclass
class Scene:
    """一个游戏场景（细粒度锚点）。"""
    id: str = ""                    # 如 "S-03"
    label: str = ""                 # 语义名，如 "第二场·冲突与合作"
    stage: str = ""                 # 剧情阶段（粗），如 "第二场"
    location_text: str = ""         # 文字定位，如 "莱塔文娱后台·化妆间"
    sequence: int = 0               # 全模组场景顺序
    visits: List[VisitInfo] = field(default_factory=list)
    is_background: bool = False     # 是否背景/设定（无时间线，游戏开始前注入）


@dataclass
class ModuleChunk:
    """模组的一个可检索信息块（带完整披露元数据）。"""
    id: str = ""                    # 唯一 id
    text: str = ""                  # 当前默认文本（level 1 或无条件文本）
    page: int = 0
    scene_id: str = ""
    scene_label: str = ""
    stage: str = ""
    audience: str = ""              # all / 主持人 / 玩家
    block_type: str = "narrative"   # narrative/dialogue/gm_guide/npc/scene_desc
    sequence: int = 0               # 场景内顺序（线性时间线）
    location_text: str = ""
    npc_ids: List[str] = field(default_factory=list)
    disclosure_levels: List[DisclosureLevel] = field(default_factory=list)
    is_background: bool = False     # 是否背景/设定（游戏开始前注入，不参与阶段防剧透）


@dataclass
class ModuleBook:
    """一本模组的完整结构化表示。"""
    source: str = ""                # 源文件路径
    title: str = ""
    author: str = ""
    stages: List[str] = field(default_factory=list)      # 全部阶段（按序，含背景与剧情）
    plot_stages: List[str] = field(default_factory=list)        # 线性剧情阶段（防剧透用）
    background_stages: List[str] = field(default_factory=list)  # 背景/设定阶段（游戏开始前注入）
    scenes: List[Scene] = field(default_factory=list)
    chunks: List[ModuleChunk] = field(default_factory=list)
    npcs: List[dict] = field(default_factory=list)       # 附录 NPC 条目
    annotated: bool = False         # 是否已经 GM/LLM 标注（conditions/levels）
    detected: dict = field(default_factory=dict)         # 解析器选用的检测方法/质量分


# ---------------------------------------------------------------------------
# 可见性过滤器（调用方传入，只用于检索过滤）
# ---------------------------------------------------------------------------

@dataclass
class VisibilityFilter:
    """检索时的可见性过滤器。

    由调用方（GM 应用）基于自身游戏状态构造并传入。
    本项目不维护状态，只按此过滤器在检索前物理剔除不可见块。
    """
    scene_id: Optional[str] = None        # 当前场景 id；None=不限场景
    location_text: Optional[str] = None   # 当前地点文字；None=不限
    stage: Optional[str] = None           # 当前剧情阶段；None=不限（GM 全量）
    stage_order: Optional[List[str]] = None  # 阶段顺序（用于"截至该阶段"语义）
    audience: str = "主持人"              # 当前视角
    met_visits: Dict[str, int] = field(default_factory=dict)   # {scene_id: 已进入次数}
    met_conditions: Set[str] = field(default_factory=set)      # 已满足的条件 id

    def is_visible(self, meta: dict) -> bool:
        """判断一条带模组元数据的记录在当前过滤器下是否可见（硬约束）。

        模式区分（关键设计）：
          - 调用方未设置 stage / scene_id（即 GM 全量检索/准备阶段）：
            → 视为「主持人全知」，不做阶段与条件过滤，全部内容可见，
              以便 GM 前瞻准备与动态调整剧情。
          - 调用方设置了 stage（即「玩家当前只推进到该阶段」）：
            → 应用阶段闸 + 条件闸，未解锁的 chunk 物理不可见（防剧透）。
              阶段语义为「截至当前阶段」：能看到 stage_order 中位于当前
              stage 之前及自身的内容，看不到之后的内容（线性防剧透）。

        Args:
            meta: 模组 chunk 的元数据字典（module_chunker 写入的 meta 字段，
                  含 scene_id/stage/audience/location_text/conditions 等）。

        Returns:
            是否可见。未解锁的 chunk 返回 False（物理不可见，防剧透）。
        """
        if not meta:
            return True  # 无模组元数据的普通块，不做模组级过滤
        # 背景/设定块：无时间线，游戏开始前就应注入（不参与阶段防剧透）。
        # 但若 GM 设为「主持人专用」，仍受视角闸约束（玩家不可见）。
        if meta.get("is_background"):
            return meta.get("audience") in (None, "all", self.audience)
        # GM 全量模式：未限制阶段/场景 → 全部可见（供 GM 准备与前瞻）
        is_player_limited = bool(self.stage or self.scene_id or self.location_text)
        if not is_player_limited:
            return True
        # 1. 剧情阶段大闸（截至当前阶段）
        if self.stage and meta.get("stage"):
            if self.stage_order:
                cur_idx = self._stage_index(self.stage)
                blk_idx = self._stage_index(meta["stage"])
                if cur_idx < 0 or blk_idx < 0 or blk_idx > cur_idx:
                    return False
            elif meta["stage"] != self.stage:
                return False
        # 2. 场景闸
        if self.scene_id and meta.get("scene_id") \
                and meta["scene_id"] != self.scene_id:
            return False
        if self.location_text and meta.get("location_text") \
                and self.location_text not in meta["location_text"]:
            return False
        # 3. 视角闸
        if meta.get("audience") not in (None, "all", self.audience):
            return False
        # 4. 多级披露闸（仅玩家受限模式应用）：该块所有条件需全部满足
        conds = meta.get("conditions") or []
        for cond in conds:
            if cond.get("id") not in self.met_conditions:
                return False
        # 5. 场景访问次数闸（若指定了场景进入次数）
        if self.met_visits and meta.get("scene_id"):
            allowed = self.met_visits.get(meta["scene_id"], 0)
            if allowed < 1:
                return False
        return True

    def _stage_index(self, stage: str) -> int:
        """返回阶段在 stage_order 中的下标；未知阶段返回 -1。"""
        if not self.stage_order:
            return -1
        try:
            return self.stage_order.index(stage)
        except ValueError:
            return -1

    def resolved_level(self, meta: dict) -> Optional[int]:
        """返回当前条件下可披露的最高 disclosure_level（逐级解锁）。

        Args:
            meta: 模组 chunk 元数据字典。

        Returns:
            可披露的最高 level；无多级披露时为 1。
        """
        level = meta.get("disclosure_level") or 1
        conds = meta.get("conditions") or []
        if not conds:
            return level
        # 条件全部满足才可见当前级
        for cond in conds:
            if cond.get("id") not in self.met_conditions:
                return level - 1 if level > 1 else 0  # 0 表示当前级也未解锁
        return level
