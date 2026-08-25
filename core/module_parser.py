# -*- coding: utf-8 -*-
"""模组 PDF 解析：把任意模组转成结构化 ModuleBook（场景树 + 信息块）。

与规则书 parser（pdf_loader）的关键区别：
  - 模组没有统一格式，作者书写风格差异极大，因此不能依赖「编号正则/标题关键词」。
  - 采用「检测器链 + 质量分降级」策略，信号来源依次为：

    L1 书签（Outline）   : PDF 自带书签，最可靠（模组普遍没有，有则直接用）
    L2 目录页（TOC）      : 解析目录页「标题→页码」映射，重建章节骨架
    L3 排版（Layout）     : 字号/加粗分层，识别标题边界（与作者文字风格无关）
    L4 LLM 兜底          : 以上均不可靠时，用 LLM 语义理解文档结构

  - 每个检测器输出质量分，低于阈值自动降级，与 pdf_loader 架构一致。
  - 场景确定后做「语义分块」：每个标题下正文按语义切分（场景/对话/备注/道具），
    而非仅按标题切。
"""
import json
import re
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from core.module_model import (
    Condition, DisclosureLevel, ModuleBook, ModuleChunk, Scene, VisitInfo,
)

try:
    import pymupdf as fitz
except ImportError:
    import fitz


# ---------------------------------------------------------------------------
# 场景定义（检测器输出）
# ---------------------------------------------------------------------------

@dataclass
class ModuleSceneDef:
    """一个待解析的场景定义（由各检测器产出）。"""
    title: str
    page: int              # 起始页码
    stage_hint: str = ""   # 剧情阶段提示
    is_appendix: bool = False
    audience: str = "all"  # all（正文）/ 主持人（附录）
    is_background: bool = False  # 是否背景/设定（无时间线，游戏开始前注入）


@dataclass
class ModuleDetection:
    """检测器输出：场景定义 + 质量分 + 方法名。"""
    method: str
    quality: float
    scenes: List[ModuleSceneDef] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.quality >= QUALITY_THRESHOLD


# 质量阈值（与 pdf_loader 一致）
QUALITY_THRESHOLD = 0.4


# ---------------------------------------------------------------------------
# 标题分类（目录页扫描用，作为 L2 的信号）
#
# 泛用性设计：不用「特定模组的词汇」判断，而是用「结构/语义特征」分层判断：
#   1. 剧情阶段（plot）：标题含【顺序/时间/场次】推进信号（第X场/章/天、
#      第一二三次…/导入/序幕/结局/地点N/Act N 等）→ 线性时间线，防剧透用。
#   2. 背景/设定（background）：标题是【资料性章节】（角色/人物/背景/设定/
#      世界观/规则/术语/附录/道具/装备/主持人手册等）→ 无时间线，开始前注入。
#   3. 兜底：短标题按普通场景处理。
# ---------------------------------------------------------------------------

# 明确非内容标题（跳过）
_NON_SCENE_TITLES = {
    "目录", "前言", "模组作者", "作者", "译者", "使用许可", "CC 协议",
    "版权声明", "特别声明", "鸣谢", "后记", "鸣谢与后记", "致谢", "简介",
    "模组正文", "模组附录", "正文", "附录内容", "封面", "封底",
}

# ---- 剧情阶段（plot）的通用顺序信号 ----
# 场次/章节编号：第X场/第X章/第X部分/第X幕/第X天/第X次
_PLOT_NUMBER = r"第[一二三四五六七八九十百\d]+[场章幕部分次天]"
# 中文序数开头：第一场/最终场/序章/正篇/终章
_PLOT_ORDINAL = r"(第[一二三四五六七八九十百\d]+|最终|末|序|终)[场章幕部分]"
_PLOT_PREFIX = re.compile(
    r"^(?:"
    + _PLOT_NUMBER                      # 第X场/章/幕/部分/天
    + r"|" + _PLOT_ORDINAL              # 第一场/最终章/序章/终章
    + r"|导入|序幕|开场|开场白"          # 开场
    + r"|结局|尾声|终章|终幕|收尾|大结局|落幕"  # 收尾
    + r"|地点[一二三四五六七八九十\d]+|场景[一二三四五六七八九十\d]+"  # 地点推进
    + r"|抵达|进入|前往|启程"            # 移动/推进
    + r")\s*[·:：\-\s]?"
)
# 英文顺序信号
_PLOT_PREFIX_EN = re.compile(
    r"^(Chapter|CHAPTER|Scene|SCENE|Act|ACT|Part|Stage)\s*\d+"
    r"|^(Day|Day\s*\d+|Day\s+[一二三四五六七八九十]+)"
    r"|^(Prologue|Opening|Epilogue|Final|Ending)"
)

# ---- 背景/设定（background）的通用资料性特征 ----
# 使用「包含匹配」：关键词出现在标题任意位置即视为资料性章节
# （如 "玩家可以了解的模组背景" 含"背景"，"与麦克塔维什教授的会面" 含"会面"）
# 背景/设定类关键词
_BG_KEYWORDS = [
    "背景", "设定", "世界观", "缘起", "由来", "起因", "年表", "地图",
    "角色", "人物", "NPC", "怪物", "敌人", "盟友",
    "资料", "术语", "名词", "规则", "流程", "赛制", "简介", "概述",
    "清单", "索引", "手册", "指南", "简报", "道具", "装备", "物品",
    "奖励", "战利品", "会面", "会见", "展示", "附录",
    "须知", "说明", "介绍", "导览", "合订本",
]
# 面向主持人/守密人/玩家（PL 须知等）
_BG_AUDIENCE = re.compile(
    r"^(面向|给|为)?(主持人|守密人|GM|玩家|PL|调查员|PC)[的所]?"
    r"(内容|须知|手册|背景|提示|部分)?"
)
# 明确「面向PL/主持人」作为背景（不论后续内容）
_BG_AUDIENCE_HARD = ("面向PL", "面向主持人", "面向玩家", "面向守密人", "主持人须知",
                     "守密人须知", "PL须知", "玩家须知")

# 规则/术语/流程类（通用「资料说明」信号）
_BG_INFO_HEAD = re.compile(
    r"^(规则|术语|设定集|资料|简介|导言|导览|概述|总览|核心规则|游戏规则)"
)

# 语义章节的 stage 提示（剧情向，通用开场/结局）
_SEMANTIC_STAGE_HINTS = {
    "介绍": "介绍", "引入": "引入", "引入调查员": "引入调查员", "抵达": "抵达",
    "给故事一个结局": "结局", "结局": "结局", "尾声": "结局", "收尾": "结局",
    "调查": "调查", "序章": "序幕", "序幕": "序幕",
}


# 面向主持人/守密人（主持人机密：对玩家保密）
_GM_HARD = ("面向主持人", "面向守密人", "给主持人的", "给守密人的",
            "主持人手册", "守密人手册", "主持人专用", "仅限主持人",
            "主持人须知", "守密人须知", "GM专用", "GM手册")
# 面向玩家（玩家可见：开始前即可阅读）
_PL_HARD = ("面向PL", "面向玩家", "面向PC", "玩家可以了解", "PL须知",
            "玩家须知", "玩家手册", "玩家资料")
# 精确「面向玩家」正则（判定玩家可见；需在 GM 判定之前，避免"玩家的X"被误判）
_PL_AUDIENCE = re.compile(
    r"^(面向|给|为)?(玩家|PL|PC|调查员)(?:可以了解|须知|手册|资料|背景)?"
)
# 精确「面向主持人/守密人」正则（主持人机密；不匹配"玩家"）
_GM_AUDIENCE = re.compile(
    r"^(面向|给|为|仅限|供)?(主持人|守密人|GM|DM|KP)(?:专用|须知|手册|内容|部分|使用)?"
)
# 模组机密类背景（含关键剧透：故事背景/原创背景等，对玩家保密）
_GM_BG_HARD = ("故事背景", "原创背景", "模组背景", "剧情背景", "事件背景",
               "真相对照", "真相", "幕后")


def _infer_audience(cat: str, title: str) -> str:
    """根据分类与标题推断 audience（主持人专用 / all）。

    防剧透第一道防线：面向主持人/守密人、以及「故事背景/原创背景」等
    含关键剧透的资料章节，在解析阶段就标记为主持人专用，不依赖事后标注。

    顺序：先判「明确面向玩家」（PL/PC/玩家），再判「面向主持人」。
    因 _BG_AUDIENCE 模式同时匹配 GM 与 PL，必须先排除玩家再判主持人，
    避免「面向玩家」被误判为主持人专用。
    """
    # 统一去空格再判断，兼容「面向 主持人」排版（对应 3.4 空格问题）
    t = title.replace(" ", "").strip()
    # 附录 → 主持人专用
    if cat == "appendix":
        return "主持人"
    # 明确面向玩家 → 玩家可见（开始前即可阅读）
    if t.startswith(_PL_HARD) or _PL_AUDIENCE.match(t):
        return "all"
    # 明确面向主持人/守密人 → 主持人专用（用精确 GM 正则，不误伤"玩家的X"）
    if t.startswith(_GM_HARD) or _GM_AUDIENCE.match(t):
        return "主持人"
    # 故事背景/原创背景等含关键剧透的资料章节 → 主持人专用
    if cat == "background" and any(kw in t for kw in _GM_BG_HARD):
        return "主持人"
    return "all"


def _classify_toc_title(title: str) -> Tuple[str, str]:
    """对目录页标题分类（仅用于 L2 目录页扫描）。

    Returns:
        (分类, stage_hint)：scene/appendix/background/skip
        background = 背景/设定（无时间线，游戏开始前注入）
    """
    t = title.strip()
    if not t or t in _NON_SCENE_TITLES:
        return "skip", ""

    # 1. 剧情阶段：含明确的顺序/时间/场次推进信号 → 线性时间线（防剧透）
    if _PLOT_PREFIX.match(t) or _PLOT_PREFIX_EN.match(t):
        return "scene", _extract_stage(t)

    # 2. 面向主持人/守密人/玩家的资料章节 → 背景（开始前注入给对应对象）
    if t.startswith(_BG_AUDIENCE_HARD) or _BG_AUDIENCE.match(t):
        return "background", "背景"

    # 3. 背景/设定：标题任意位置含资料性关键词（但不含剧情顺序信号）
    for kw in _BG_KEYWORDS:
        if kw in t:
            return "background", "背景"

    # 4. 规则/术语类开头的资料章节
    if _BG_INFO_HEAD.match(t):
        return "background", "背景"

    # 5. 语义章节标题（通用剧情向）
    for k, stage in _SEMANTIC_STAGE_HINTS.items():
        if t == k or t.startswith(k):
            return "scene", stage

    # 6. 兜底：短标题（2~12 字）作为普通场景
    if 2 <= len(t) <= 12:
        return "scene", t
    return "skip", ""


# ---------------------------------------------------------------------------
# 文本行提取（复用 pdf_loader 思路，本地实现避免跨模块类型耦合）
# ---------------------------------------------------------------------------

@dataclass
class Line:
    text: str
    page: int
    font_size: float
    y: float = 0.0


_CN_CHAR = r"[\u4e00-\u9fff\u3000-\u303f\uff00-\uffef]"
# 中文字符/中文标点 与 中文字符/中文标点 之间的单个空格（排版间隔，非语义分隔）
_CN_SPACE = re.compile(r"(%s) (%s)" % (_CN_CHAR, _CN_CHAR))


def _clean_cn_spacing(text: str) -> str:
    """清理中文字符间的多余空格（3.4 修复）。

    PDF 排版常在标题/居中文字中给每个汉字间加空格（如"根 据 明 日 方 舟"），
    这类空格会破坏 BM25 关键词匹配。这里只删除**中文字符之间**的单个空格，
    保留英文单词间空格与标点后空格，不影响语义。
    """
    prev = None
    while prev != text:
        prev = text
        text = _CN_SPACE.sub(r"\1\2", text)
    return text


def _extract_lines(doc: fitz.Document) -> List[Line]:
    lines: List[Line] = []
    for pno, page in enumerate(doc, start=1):
        ph = page.rect.height
        for b in page.get_text("dict")["blocks"]:
            if b.get("type") != 0:
                continue
            for ln in b.get("lines", []):
                text = "".join(s["text"] for s in ln["spans"]).strip()
                if not text:
                    continue
                # 3.4 修复：清理中文字符间的排版空格
                text = _clean_cn_spacing(text)
                if not text:
                    continue
                max_size = max(s["size"] for s in ln["spans"])
                lines.append(Line(text, pno, round(max_size, 1),
                                  ln["bbox"][1] / ph))
    return lines


# ---------------------------------------------------------------------------
# L1 书签检测
# ---------------------------------------------------------------------------

def _detect_outline(doc: fitz.Document) -> ModuleDetection:
    """L1：PDF 书签 → 场景定义。"""
    toc = doc.get_toc(simple=False)
    if not toc:
        return ModuleDetection("outline", 0.0, [])
    scenes = []
    for item in toc:
        title = item[1].strip()
        page = item[2]
        if not title or title in _NON_SCENE_TITLES:
            continue
        cat, hint = _classify_toc_title(title)
        if cat == "skip":
            continue
        scenes.append(ModuleSceneDef(
            title=title, page=page, stage_hint=hint,
            is_appendix=(cat == "appendix"),
            is_background=(cat == "background"),
            audience=_infer_audience(cat, title),
        ))
    # 书签是人工标注的准确结构，只要场景数够就给高分
    quality = 0.95 if len(scenes) >= 3 else (0.6 if scenes else 0.0)
    return ModuleDetection("outline", quality, scenes)


# ---------------------------------------------------------------------------
# L2 目录页扫描
# ---------------------------------------------------------------------------

def _parse_toc_pages(doc: fitz.Document) -> Dict[str, int]:
    """从目录页解析「标题→页码」映射。

    支持两种常见目录格式：
      A. 标题与页码在同一行，用点线连接：  "介绍 ......... 3"
      B. 标题与页码在不同行：              "导入·开幕式" 换行 "7"
    """
    toc_map: Dict[str, int] = {}
    for page in doc:
        text = page.get_text()
        if "目录" not in text:
            continue
        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        i = 0
        while i < len(lines):
            ln = lines[i]
            # 格式 A：标题 ... 页码（含点线/空白连接）
            m = re.match(r"^(.*?)[\s\.．…·]{2,}(\d{1,3})$", ln)
            if m and m.group(1).strip():
                title, pg = m.group(1).strip(), int(m.group(2))
                if 0 < pg <= doc.page_count:
                    toc_map[title] = pg
                i += 1
                continue
            # 格式 B：标题行 + 下一行纯数字页码
            if re.fullmatch(r"\d{1,3}", ln):
                i += 1
                continue
            title = ln
            if i + 1 < len(lines) and re.fullmatch(r"\d{1,3}", lines[i + 1]):
                pg = int(lines[i + 1])
                if 0 < pg <= doc.page_count:
                    toc_map[title] = pg
                i += 2
            else:
                i += 1
        break
    return toc_map


def _detect_toc(doc: fitz.Document) -> ModuleDetection:
    """L2：目录页 → 场景定义。"""
    toc = _parse_toc_pages(doc)
    scenes = []
    for title, pg in toc.items():
        cat, hint = _classify_toc_title(title)
        if cat == "skip":
            continue
        scenes.append(ModuleSceneDef(
            title=title.replace(" ", ""), page=pg, stage_hint=hint,
            is_appendix=(cat == "appendix"),
            is_background=(cat == "background"),
            audience=_infer_audience(cat, title),
        ))
    scenes.sort(key=lambda s: s.page)
    # 目录页列出的标题是可靠的章节骨架
    quality = min(0.9, 0.4 + 0.05 * len(scenes)) if scenes else 0.0
    return ModuleDetection("toc", quality, scenes)


# ---------------------------------------------------------------------------
# L3 排版检测（字号分层）
# ---------------------------------------------------------------------------

def _detect_layout(lines: List[Line]) -> ModuleDetection:
    """L3：字号分层 → 识别标题边界。

    聚类字号，找「明显大于正文」的标题字号，标记标题行作为场景边界。
    若所有文字同字号（无分层），质量低，触发 L4 LLM 兜底。
    """
    if not lines:
        return ModuleDetection("layout", 0.0, [])
    # 统计字号（排除噪声行：页码等）
    counter = Counter()
    for ln in lines:
        if re.fullmatch(r"\d+", ln.text):
            continue
        counter[ln.font_size] += 1
    if not counter:
        return ModuleDetection("layout", 0.0, [])

    # 正文字号 = 出现次数最多的字号
    body_size, _ = counter.most_common(1)[0]
    # 标题字号 = 明显大于正文的、出现次数合理（≥2）的字号，取最大的作为场景标题
    larger = sorted(
        s for s, c in counter.items() if s >= body_size * 1.2 and c >= 2
    )
    if not larger:
        # 无分层 → 排版信号不可靠
        return ModuleDetection("layout", 0.0, [])

    scene_size = larger[-1]  # 最大字号作为场景标题
    # 小节字号 = 次大的标题字号
    sub_sizes = [s for s in larger if s < scene_size]

    scenes = []
    # 用场景标题行作为场景边界
    for ln in lines:
        if ln.font_size >= scene_size * 0.9 and len(ln.text) <= 40 \
                and not re.fullmatch(r"\d+", ln.text):
            # 判断场景类型（剧情/背景/附录）
            cat, hint = _classify_toc_title(ln.text)
            is_bg = cat in ("background", "appendix")
            scenes.append(ModuleSceneDef(
                title=ln.text, page=ln.page,
                stage_hint=hint or _extract_stage(ln.text),
                is_appendix=(cat == "appendix"),
                is_background=is_bg,
                audience=_infer_audience(cat, ln.text),
            ))
    scenes.sort(key=lambda s: s.page)

    # 质量分：场景标题行数占比 + 分层可靠性
    scene_lines = len(scenes)
    if scene_lines == 0:
        return ModuleDetection("layout", 0.0, [])
    quality = min(0.75, 0.3 + 0.04 * scene_lines)
    # 若正文与标题字号太接近，可靠性打折
    if scene_size < body_size * 1.25:
        quality *= 0.6
    return ModuleDetection("layout", quality, scenes)


# ---------------------------------------------------------------------------
# L4 LLM 语义兜底
# ---------------------------------------------------------------------------

_LLM_STRUCTURE_PROMPT = """你是 TRPG 模组结构分析专家。下面是从一份模组 PDF 提取的文本（每行带页码与字号）。
请识别这份模组的**章节/场景结构**：找出主要的场景标题及其起始页码，判断每个场景的性质。

【文本】
{text}

请输出 JSON（不要多余文字）：
{{
  "scenes": [
    {{"title": "场景标题", "page": 页码, "stage": "阶段名或空", "appendix": false, "audience": "all"}}
  ]
}}
规则：
- 只输出真正的场景/章节边界，不要输出普通正文。
- stage 填剧情阶段（如 第一场/结局/地点1/介绍），无法判断填空字符串。
- appendix=true 表示是附录/参考材料（NPC表、道具等），audience 填 "主持人"。
- 正文场景 audience 填 "all"。
"""


def _detect_llm(lines: List[Line], llm_cfg) -> ModuleDetection:
    """L4：LLM 语义兜底 → 场景定义。"""
    if llm_cfg is None or not llm_cfg.api_key:
        return ModuleDetection("llm", 0.0, [])
    try:
        from langchain_openai import ChatOpenAI
        # 抽样：每页取前几行 + 大字号行，控制 token
        sampled = []
        per_page = {}
        for ln in lines:
            per_page.setdefault(ln.page, []).append(ln)
        for pg in sorted(per_page):
            rows = per_page[pg]
            # 每页取 大字号行 + 前 3 行（含标题）
            big = [r for r in rows if r.font_size >= 13]
            head = rows[:2]
            pick = (big[:4] if big else []) + head
            for r in pick:
                sampled.append(f"[p{r.page}|{r.font_size}] {r.text[:80]}")
        prompt = _LLM_STRUCTURE_PROMPT.format(text="\n".join(sampled))
        llm = ChatOpenAI(model=llm_cfg.model, api_key=llm_cfg.api_key,
                         base_url=llm_cfg.base_url, temperature=0)
        resp = llm.invoke(prompt)
        content = resp.content.strip().strip("`")
        if content.startswith("json"):
            content = content[4:].strip()
        data = json.loads(content)
        scenes = []
        for s in data.get("scenes", []):
            scenes.append(ModuleSceneDef(
                title=s.get("title", "").strip(), page=int(s.get("page", 1)),
                stage_hint=s.get("stage", ""),
                is_appendix=bool(s.get("appendix")),
                audience=s.get("audience", "all"),
            ))
        scenes = [s for s in scenes if s.title and s.page > 0]
        quality = 0.5 if scenes else 0.0
        return ModuleDetection("llm", quality, scenes)
    except Exception as e:
        # 日志走 stderr：MCP stdio 的 stdout 只承载 JSON-RPC 报文
        print(f"[module_parser LLM 警告] 结构识别失败: {e}",
              file=sys.stderr, flush=True)
        return ModuleDetection("llm", 0.0, [])


# ---------------------------------------------------------------------------
# 检测器链选择
# ---------------------------------------------------------------------------

def _select_detection(chain: List[ModuleDetection]) -> ModuleDetection:
    """选择第一个质量达标的检测器。"""
    for det in chain:
        if det.ok:
            return det
    return max(chain, key=lambda d: d.quality)


# ---------------------------------------------------------------------------
# 阶段 / 地点辅助
# ---------------------------------------------------------------------------

def _extract_stage(title: str) -> str:
    """从场景标题提取剧情阶段（支持多种模组风格）。"""
    m = re.match(r"^(导入|第一场|第二场|第三场|结局|第[一二三四五六七八九十]+场)", title)
    if m:
        return m.group(1)
    m = re.match(r"^地点[一二三四五六七八九十\d]+[：:]?", title)
    if m:
        return m.group(0).replace("：", "").replace(":", "")
    m = re.match(r"^第[一二三四五六七八九十]+[章节部分]", title)
    if m:
        return m.group(0)
    # 语义标题：先精确匹配，再最长前缀匹配（避免"引入"吞掉"引入调查员"）
    for k, stage in _SEMANTIC_STAGE_HINTS.items():
        if title == k:
            return stage
    best = ""
    best_len = 0
    for k, stage in _SEMANTIC_STAGE_HINTS.items():
        if title.startswith(k) and len(k) > best_len:
            best, best_len = stage, len(k)
    if best:
        return best
    return title


def _infer_location(title: str) -> str:
    """从场景标题推断地点（启发式，可人工修正）。"""
    t = title.strip()
    m = re.match(r"^地点[一二三四五六七八九十\d]+[：:]?\s*(.*)$", t)
    if m and m.group(1).strip():
        return m.group(1).strip()
    m = re.match(r"^.+[：:·]\s*(.*)$", t)
    if m and m.group(1).strip():
        return m.group(1).strip()
    return t


# ---------------------------------------------------------------------------
# 语义分块
# ---------------------------------------------------------------------------

def _classify_line(text: str) -> str:
    """根据单行文本判断块类型。"""
    t = text.strip()
    if re.match(r"^[QA][:：]", t):
        return "dialogue"
    if re.match(r"^#", t):
        return "action_note"
    if re.match(r"^关于.+(：|:)", t):
        return "setting"
    if any(kw in t for kw in ("主持人", "守密人", "玩家可以", "玩家在此",
                              "注意：", "引导玩家", "本模组", "自由RP",
                              "给守密人的备注", "给主持人的备注")):
        return "gm_guide"
    return "narrative"


_SEMANTIC_SEPARATORS = [
    (re.compile(r"^[QA][:：]"), "dialogue"),
    (re.compile(r"^给守密人的备注|^给主持人的备注"), "gm_guide"),
    (re.compile(r"^黑水溪展示材料|^展示材料"), "handout"),
    (re.compile(r"^关于.+(：|:)"), "setting"),
]

# 子场景标题（3.3 修复）：识别「项目一：源石虫赛跑」「任务2：」「第一关：」等
# 带编号+冒号的短标题行，作为场景内强制分块边界（不新建场景，但独立成块）。
# 避免同页多个小游戏全塞进一个大 chunk，提升检索精度。
_SUBSCENE_HEADER = re.compile(
    r"^(?:第)?[一二三四五六七八九十百\d]+(?:[\.:：、])"
    r"|^(?:项目|任务|关卡|环节|回合|比赛)[一二三四五六七八九十百\d]*[\.:：、]"
)


def _chunk_scene_text(scene: Scene, lines: List[Line],
                      audience: str = "all") -> List[ModuleChunk]:
    """把一个场景的文本切分成信息块，识别块类型并做语义分块。"""
    chunks: List[ModuleChunk] = []
    seq = 0
    buf: List[str] = []
    cur_type = "narrative"

    def flush():
        nonlocal buf, seq
        if not buf:
            return
        seq += 1
        text = "\n".join(buf).strip()
        conds = _auto_extract_conditions(text)
        chunks.append(ModuleChunk(
            id=f"SCENE{scene.id}_C{seq:02d}",
            text=text,
            page=0,
            scene_id=scene.id,
            scene_label=scene.label,
            stage=scene.stage,
            audience=audience,
            block_type=cur_type,
            sequence=seq,
            location_text=scene.location_text,
            is_background=scene.is_background,
            disclosure_levels=(
                [DisclosureLevel(level=1, conditions=conds, text=text)]
                if conds else [DisclosureLevel(level=1, conditions=[], text=text)]
            ),
        ))
        buf = []

    for ln in lines:
        t = ln.text.strip()
        if not t:
            continue
        if re.match(r"^[—-]{4,}", t):      # 分隔线：强制切块
            flush()
            continue
        if _SUBSCENE_HEADER.match(t):      # 子场景标题（项目一：/任务2：等）：强制切块
            flush()
            cur_type = "narrative"          # 子标题开启新块
            buf.append(t)
            continue
        bt = _classify_line(t)
        if bt != cur_type and buf and len(buf) >= 3:
            flush()
        cur_type = bt
        buf.append(t)
    flush()
    return chunks


# ---------------------------------------------------------------------------
# 条件抽取
# ---------------------------------------------------------------------------

_COND_PATTERNS = [
    (re.compile(r"(.{0,20})侦查成功", re.S), "check", "侦查"),
    (re.compile(r"(.{0,20})检定成功", re.S), "check", ""),
    (re.compile(r"(.{0,20})如果玩家(?:找到|发现|调查|拆开)(.{0,20})"), "action", ""),
    (re.compile(r"(.{0,20})需要.{0,4}检定"), "check", ""),
    (re.compile(r"(.{0,20})(?:成功才能|成功后|才能发现|才能获得)"), "check", ""),
]


def _auto_extract_conditions(text: str) -> List[Condition]:
    """从文本自动抽取明显的条件提示（无法自动的留待人工标注）。"""
    conds: List[Condition] = []
    used = set()
    for pat, ctype, skill in _COND_PATTERNS:
        m = pat.search(text)
        if m:
            cond_id = f"auto_{ctype}_{len(conds) + 1}"
            if cond_id not in used:
                used.add(cond_id)
                conds.append(Condition(
                    id=cond_id, type=ctype, desc=m.group(1).strip() or text[:20],
                    skill=skill,
                ))
    return conds


# ---------------------------------------------------------------------------
# 主入口
# ---------------------------------------------------------------------------

def parse_module(file_path: str, llm_cfg=None) -> ModuleBook:
    """解析模组 PDF，返回 ModuleBook（场景树 + 分块，未标注）。

    Args:
        file_path: 模组 PDF 路径
        llm_cfg: LLM 配置（L4 兜底用）。None 则跳过 LLM 检测。
    """
    doc = fitz.open(file_path)
    lines = _extract_lines(doc)

    # 检测器链：L1 书签 → L2 目录页 → L3 排版 → L4 LLM
    chain = [
        _detect_outline(doc),
        _detect_toc(doc),
        _detect_layout(lines),
        _detect_llm(lines, llm_cfg),
    ]
    det = _select_detection(chain)

    book = ModuleBook(source=str(Path(file_path).resolve()),
                      title=Path(file_path).stem)
    book.detected = {"method": det.method, "quality": round(det.quality, 3),
                     "chain": {d.method: round(d.quality, 3) for d in chain}}

    # 构建场景（用 (page, y) 坐标处理同页多场景）
    # 为每个场景定位标题行位置，作为文本归属的分界点
    boundaries = [_locate_scene_start(sd, lines, doc.page_count)
                  for sd in det.scenes]
    scene_chunks: List[ModuleChunk] = []
    for i, sd in enumerate(det.scenes):
        start = boundaries[i]
        end = boundaries[i + 1] if i + 1 < len(boundaries) \
            else (doc.page_count + 1, 0.0)
        stage = _extract_stage(sd.title) or sd.stage_hint
        scene = Scene(
            id=f"S-{i + 1:02d}",
            label=sd.title,
            stage=stage,
            location_text=_infer_location(sd.title),
            sequence=i + 1,
            visits=[VisitInfo(visit_no=1, text="")],
            is_background=sd.is_background or sd.is_appendix,
        )
        scene_lines = [ln for ln in lines
                       if (ln.page, ln.y) >= start and (ln.page, ln.y) < end]
        chunks = _chunk_scene_text(scene, scene_lines, audience=sd.audience)
        book.scenes.append(scene)
        scene_chunks.extend(chunks)

    book.chunks = scene_chunks
    book.stages = list(dict.fromkeys(c.stage for c in scene_chunks if c.stage))
    # 拆分：背景/设定阶段（无时间线，游戏开始前注入）与线性剧情阶段（防剧透用）
    book.background_stages = list(dict.fromkeys(
        c.stage for c in scene_chunks if c.stage and c.is_background))
    # 剧情阶段 = 全部阶段 - 背景阶段（按出现顺序）
    book.plot_stages = [s for s in book.stages if s not in book.background_stages]
    book.annotated = False
    return book


def _locate_scene_start(sd: ModuleSceneDef, lines: List[Line],
                        page_count: int) -> Tuple[int, float]:
    """定位场景标题行的 (page, y) 坐标，作为该场景文本区间的起点。

    优先匹配该页中文本包含标题的行；找不到则退化为该页顶部。
    """
    title = sd.title.strip()
    page_cands = [ln for ln in lines if ln.page == sd.page]
    if not page_cands:
        return (sd.page, 0.0)
    # 精确匹配：行文本包含标题
    for ln in page_cands:
        if title and title in ln.text:
            return (ln.page, ln.y)
    # 兜底：取该页顶部（y 最小）的行
    top = min(page_cands, key=lambda ln: ln.y)
    return (top.page, top.y)


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    pdf = Path(sys.argv[1]) if len(sys.argv) > 1 \
        else Path("data/modules/多索雷斯狂欢节pro/多索雷斯狂欢节pro.pdf")
    book = parse_module(str(pdf))
    print(f"title: {book.title}")
    print(f"method: {book.detected}")
    print(f"stages: {book.stages}")
    print(f"scenes: {len(book.scenes)}")
    for sc in book.scenes:
        print(f"  {sc.id} | {sc.label} | stage={sc.stage} | loc={sc.location_text}")
    print(f"chunks: {len(book.chunks)}")
