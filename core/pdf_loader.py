# -*- coding: utf-8 -*-
"""PDF 解析与结构识别。

设计目标：适配「任意 TRPG 规则书」，不硬编码任何具体书籍特征。

结构识别采用「书签优先，自动探测兜底」策略：
  1. 优先读取 PDF 书签（outline/目录树），这是最精确、最通用的章节结构来源。
  2. 书签缺失或不可用时，退回自动探测（字号 + 编号模式）。

产物：结构化的页面块（带 page / y 坐标 / 字号 / 类型标签），
      以及章节结构树（用于后续父子文档关系）。
"""
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set

try:
    import pymupdf as fitz  # PyMuPDF 新导入方式
except ImportError:  # 兼容旧版
    import fitz

from config import BookProfile


@dataclass
class TextLine:
    """单行文本及其位置/格式信息。"""
    text: str
    page: int
    font_size: float
    y: float
    x: float = 0.0


@dataclass
class PageBlock:
    """一个语义块（可能由多行合并），带类型标签。"""
    text: str
    page: int
    kind: str                 # "chapter" | "section" | "body" | "noise" | "toc"
    font_size: float
    y: float
    section: Optional[str] = None   # 所属小节标题
    chapter: Optional[str] = None   # 所属章节标题


@dataclass
class OutlineNode:
    """书签树节点。"""
    title: str
    page: int
    level: int
    children: List["OutlineNode"] = field(default_factory=list)


@dataclass
class ParsedBook:
    """解析结果。"""
    source: str
    pages: int
    total_chars: int
    blocks: List[PageBlock] = field(default_factory=list)
    profile: BookProfile = field(default_factory=BookProfile)
    detected: dict = field(default_factory=dict)
    outline: List[OutlineNode] = field(default_factory=list)  # 章节树
    used_outline: bool = False  # 是否使用了书签


# ---------------------------------------------------------------------------
# 书签（outline）解析
# ---------------------------------------------------------------------------

def _parse_outline(doc: fitz.Document) -> List[OutlineNode]:
    """读取 PDF 书签，构建章节树。"""
    toc = doc.get_toc(simple=False)
    if not toc:
        return []

    nodes: List[OutlineNode] = []
    stack: List[OutlineNode] = []
    for item in toc:
        level = item[0]
        title = item[1].strip()
        page = item[2]
        node = OutlineNode(title=title, page=page, level=level)
        # 维护栈：找到合适的父节点
        while stack and stack[-1].level >= level:
            stack.pop()
        if stack:
            stack[-1].children.append(node)
        else:
            nodes.append(node)
        stack.append(node)
    return nodes


def _outline_to_flat(outline: List[OutlineNode]) -> List[OutlineNode]:
    """书签树展开成扁平列表（保持顺序）。"""
    result: List[OutlineNode] = []
    for node in outline:
        result.append(node)
        result.extend(_outline_to_flat(node.children))
    return result


# ---------------------------------------------------------------------------
# 文本行提取
# ---------------------------------------------------------------------------

def _extract_lines(doc: fitz.Document) -> List[TextLine]:
    """提取全部文本行（含坐标、字号）。"""
    lines: List[TextLine] = []
    for page_no, page in enumerate(doc, start=1):
        ph = page.rect.height
        d = page.get_text("dict")
        for b in d["blocks"]:
            if b.get("type") != 0:
                continue
            for line in b.get("lines", []):
                text = "".join(s["text"] for s in line["spans"]).strip()
                if not text:
                    continue
                max_size = max(s["size"] for s in line["spans"])
                y = line["bbox"][1]
                x = line["bbox"][0]
                lines.append(TextLine(text, page_no, round(max_size, 1), y / ph, x))
    return lines


def _detect_repetitive_pages(lines: List[TextLine]) -> Set[int]:
    """识别「文本高度重复」的页（封面/装饰页/版权页）。

    判据：某页内，同一文本出现次数占该页总行数的比例过高。
    这类页通常是无信息量的封面或装饰图。
    """
    from collections import defaultdict
    page_lines = defaultdict(list)
    for ln in lines:
        page_lines[ln.page].append(ln.text)

    repetitive: Set[int] = set()
    for pg, texts in page_lines.items():
        if len(texts) < 5:
            continue
        counter = Counter(texts)
        most, count = counter.most_common(1)[0]
        # 最频繁文本占该页 40% 以上，且重复 ≥4 次 → 判定为重复页
        if count >= 4 and count / len(texts) >= 0.4:
            repetitive.add(pg)
    return repetitive


# ---------------------------------------------------------------------------
# 自动探测（书签缺失时的兜底）
# ---------------------------------------------------------------------------

def _detect_noise(lines: List[TextLine]) -> Set[str]:
    """检测页眉/页脚噪声（文本型：页码、固定页眉）。"""
    counter = Counter()
    for ln in lines:
        if ln.y > 0.93:
            counter[ln.text] += 1
    total_pages = len({ln.page for ln in lines})
    threshold = max(3, int(total_pages * 0.5))
    noise = {t for t, c in counter.items() if c >= threshold}
    for ln in lines:
        if re.fullmatch(r"\d+", ln.text):
            noise.add(ln.text)
    return noise


def _detect_toc_pages(lines: List[TextLine]) -> Set[int]:
    """识别目录页。"""
    from collections import defaultdict
    page_toc = defaultdict(int)
    page_total = defaultdict(int)
    for ln in lines:
        page_total[ln.page] += 1
        if "......" in ln.text or "…" in ln.text:
            page_toc[ln.page] += 1
        elif re.search(r"(\d{1,4})\s*$", ln.text) and len(ln.text) > 8:
            page_toc[ln.page] += 1
    toc_pages = set()
    for pg, total in page_total.items():
        if total > 0 and page_toc[pg] / total > 0.5:
            toc_pages.add(pg)
    return toc_pages


def _detect_section_pattern(lines: List[TextLine], toc_pages: Set[int]) -> Optional[str]:
    """探测小节编号模式。"""
    candidates = [
        r"^\d+\.\d+\.\d+",
        r"^\d+\.\d+",
        r"^第[一二三四五六七八九十百]+[节条]",
        r"^(Chapter|CHAPTER)\s+\d+",
        r"^\d+[\s、.．]",
    ]
    counts = Counter()
    for ln in lines:
        if ln.page in toc_pages:
            continue
        for pat in candidates:
            if re.match(pat, ln.text):
                counts[pat] += 1
                break
    if counts:
        return counts.most_common(1)[0][0]
    return None


def _detect_chapter_pattern(lines: List[TextLine], toc_pages: Set[int]) -> Optional[str]:
    """探测章标题编号模式。"""
    candidates = [
        r"^第[一二三四五六七八九十百]+章",
        r"^(Chapter|CHAPTER)\s+\d+$",
        r"^第[一二三四五六七八九十百]+部分",
    ]
    counts = Counter()
    for ln in lines:
        if ln.page in toc_pages:
            continue
        for pat in candidates:
            if re.match(pat, ln.text):
                counts[pat] += 1
                break
    if counts:
        return counts.most_common(1)[0][0]
    return None


class StructureDetector:
    """结构探测器（书签缺失时的兜底方案）。"""

    def __init__(self, lines: List[TextLine], profile: BookProfile):
        self.lines = lines
        self.profile = profile
        self.noise: Set[str] = set()
        self.toc_pages: Set[int] = set()
        self.section_pattern: Optional[str] = None
        self.chapter_pattern: Optional[str] = None

    def detect(self) -> dict:
        self.noise = _detect_noise(self.lines)
        self.toc_pages = _detect_toc_pages(self.lines)
        self.section_pattern = self.profile.section_pattern or _detect_section_pattern(
            self.lines, self.toc_pages
        )
        self.chapter_pattern = self.profile.chapter_pattern or _detect_chapter_pattern(
            self.lines, self.toc_pages
        )
        return {
            "noise_count": len(self.noise),
            "toc_pages": sorted(self.toc_pages),
            "section_pattern": self.section_pattern,
            "chapter_pattern": self.chapter_pattern,
        }

    def label(self, line: TextLine) -> str:
        """给单行打标签（兜底：靠编号模式 + 位置）。"""
        t = line.text.strip()
        # 位置型噪声
        if line.y < 0.05 or line.y > 0.93:
            return "noise"
        if t in self.noise or re.fullmatch(r"\d+", t):
            return "noise"
        if line.page in self.toc_pages:
            return "toc"
        if self.chapter_pattern and re.match(self.chapter_pattern, t) and len(t) <= 60:
            return "chapter"
        if self.section_pattern and re.match(self.section_pattern, t) and len(t) <= 60:
            return "section"
        return "body"


# ---------------------------------------------------------------------------
# 书签优先的标签器
# ---------------------------------------------------------------------------

class OutlineLabeller:
    """基于书签的标签器：用书签标题+页码精确定位章节边界。"""

    def __init__(self, outline: List[OutlineNode]):
        # 构建「页码 -> 该页起始的小节标题」映射，及章节/小节标题集合
        self.flat = _outline_to_flat(outline)
        self.chapter_titles: Set[str] = set()
        self.section_titles: Set[str] = set()
        for n in self.flat:
            if n.level == 1:
                self.chapter_titles.add(n.title)
            else:
                self.section_titles.add(n.title)

    def match(self, text: str) -> Optional[str]:
        """若文本行正好是书签标题，返回类型。"""
        t = text.strip()
        if t in self.chapter_titles:
            return "chapter"
        if t in self.section_titles:
            return "section"
        return None


# ---------------------------------------------------------------------------
# 检测器链（按优先级降级）
# ---------------------------------------------------------------------------

# 每种检测方式的质量阈值，低于此值则降级到下一级
QUALITY_THRESHOLD = 0.4


class DetectionResult:
    """单种检测方式的输出：标签器 + 章节归属 + 质量分。"""

    def __init__(self, method: str, quality: float, info: dict):
        self.method = method
        self.quality = quality  # 0~1，越高越可靠
        self.info = info

    def label(self, line: TextLine) -> str:
        raise NotImplementedError

    def chapter_of(self, page: int) -> Optional[str]:
        return None

    def section_of(self, page: int) -> Optional[str]:
        return None


class OutlineDetection(DetectionResult):
    """L1：PDF 书签检测。"""

    def __init__(self, outline: List[OutlineNode], pages: int):
        flat = _outline_to_flat(outline)
        self.flat = flat
        self.pages = pages
        labeller = OutlineLabeller(outline)
        self.chapter_titles = labeller.chapter_titles
        self.section_titles = labeller.section_titles

        # 质量分：书签是人工标注的准确结构，只要「基本可用」就给高分。
        # 判据：条目数足够（≥5）、且至少有一级章节标题（level==1）。
        n = len(flat)
        has_chapter = any(node.level == 1 for node in flat)
        if n < 5 or not has_chapter:
            quality = 0.0
        elif n < 10:
            quality = 0.6
        else:
            quality = 0.95

        super().__init__("outline", quality, {
            "outline_count": n,
        })

        # 预计算页码 -> 章节/小节 映射。
        # 书签已按出现顺序排列，用「区间覆盖」：每个标题负责
        # [自己的页, 下一个同级标题的页) 区间，用 = 覆盖（后面的自然优先）。
        self._chapter_by_page: Dict[int, str] = {}
        self._section_by_page: Dict[int, str] = {}

        chapters = [n for n in flat if n.level == 1]
        sections = [n for n in flat if n.level >= 2]

        for i, n in enumerate(chapters):
            end = chapters[i + 1].page if i + 1 < len(chapters) else pages + 1
            for pg in range(n.page, end):
                self._chapter_by_page[pg] = n.title

        for i, n in enumerate(sections):
            end = sections[i + 1].page if i + 1 < len(sections) else pages + 1
            for pg in range(n.page, end):
                self._section_by_page[pg] = n.title

        # 识别目录页：level-1 书签标题含「目录/目 录/CONTENTS」的页区间
        self._toc_pages: Set[int] = set()
        for i, n in enumerate(chapters):
            title = n.title.replace(" ", "")
            if "目录" in title or "CONTENTS" in title.upper():
                end = chapters[i + 1].page if i + 1 < len(chapters) else pages + 1
                for pg in range(n.page, end):
                    self._toc_pages.add(pg)

    def label(self, line: TextLine) -> str:
        if line.page in self._toc_pages:
            return "toc"
        return _label_with_outline(line, self.chapter_titles, self.section_titles)

    def chapter_of(self, page: int) -> Optional[str]:
        return self._chapter_by_page.get(page)

    def section_of(self, page: int) -> Optional[str]:
        return self._section_by_page.get(page)


class PatternDetection(DetectionResult):
    """L2：编号模式检测（第X章 / X.Y / Chapter N）。"""

    def __init__(self, lines: List[TextLine], profile: BookProfile):
        detector = StructureDetector(lines, profile)
        info = detector.detect()
        self.detector = detector
        self.section_pattern = info.get("section_pattern")
        self.chapter_pattern = info.get("chapter_pattern")

        # 质量分：匹配到编号的行数
        matched = sum(
            1 for ln in lines
            if (self.chapter_pattern and re.match(self.chapter_pattern, ln.text))
            or (self.section_pattern and re.match(self.section_pattern, ln.text))
        )
        quality = min(1.0, matched / 50.0)  # 50 个匹配即满分
        if not self.section_pattern and not self.chapter_pattern:
            quality = 0.0

        super().__init__("pattern", quality, info)

    def label(self, line: TextLine) -> str:
        return self.detector.label(line)


class FontDetection(DetectionResult):
    """L3：字号分档检测（标题字号 > 正文）。"""

    def __init__(self, lines: List[TextLine], profile: BookProfile):
        # 聚类字号
        counter = Counter()
        for ln in lines:
            if ln.y < 0.05 or ln.y > 0.93:
                continue
            if re.fullmatch(r"\d+", ln.text):
                continue
            counter[ln.font_size] += 1

        self.body_size: Optional[float] = None
        self.heading_size: Optional[float] = None
        quality = 0.0

        if counter:
            self.body_size = max(counter, key=counter.get)
            larger = sorted(
                [s for s, c in counter.items()
                 if s >= self.body_size * 1.3 and c >= 2]
            )
            if larger:
                self.heading_size = larger[-1]
                heading_lines = sum(
                    c for s, c in counter.items()
                    if s >= self.heading_size * 0.9
                )
                # 字号分档可靠度有限（标题可能和正文同字号），质量上限 0.55，
                # 确保它永远低于编号模式(0.84)和书签(0.95)，只在二者都失败时兜底。
                quality = min(0.55, heading_lines / 20.0)

        super().__init__("font", quality, {
            "body_font": self.body_size,
            "heading_font": self.heading_size,
        })

    def label(self, line: TextLine) -> str:
        t = line.text.strip()
        if line.y < 0.05 or line.y > 0.93 or re.fullmatch(r"\d+", t):
            return "noise"
        if self.heading_size and line.font_size >= self.heading_size * 0.9:
            return "section"  # 无编号信息时，统一记为 section
        return "body"


class FlatDetection(DetectionResult):
    """L4：兜底平铺（无结构，全文当正文）。"""

    def __init__(self):
        super().__init__("flat", 0.0, {})

    def label(self, line: TextLine) -> str:
        t = line.text.strip()
        if line.y < 0.05 or line.y > 0.93 or re.fullmatch(r"\d+", t):
            return "noise"
        return "body"


def _label_with_outline(line: TextLine, chapter_titles: Set[str],
                        section_titles: Set[str]) -> str:
    """书签模式下的行标签：标题靠书签标题匹配，其余按位置判噪声。"""
    t = line.text.strip()
    if line.y < 0.05 or line.y > 0.93:
        return "noise"
    if re.fullmatch(r"\d+", t):
        return "noise"
    if t in chapter_titles:
        return "chapter"
    if t in section_titles:
        return "section"
    return "body"


def _build_detection_chain(lines: List[TextLine], outline: List[OutlineNode],
                           pages: int, profile: BookProfile) -> List[DetectionResult]:
    """构建检测器链，按优先级排列。"""
    chain: List[DetectionResult] = []
    # L1 书签
    if outline:
        chain.append(OutlineDetection(outline, pages))
    # L2 编号模式
    chain.append(PatternDetection(lines, profile))
    # L3 字号分档
    chain.append(FontDetection(lines, profile))
    # L4 兜底
    chain.append(FlatDetection())
    return chain


def _select_detection(chain: List[DetectionResult]) -> DetectionResult:
    """选择第一个质量达标的检测器。"""
    for det in chain:
        if det.quality >= QUALITY_THRESHOLD:
            return det
    # 全部不达标，退回质量最高的
    return max(chain, key=lambda d: d.quality)


# ---------------------------------------------------------------------------
# 主入口
# ---------------------------------------------------------------------------

def parse_pdf(file_path: str, profile: Optional[BookProfile] = None) -> ParsedBook:
    """解析规则书 PDF，返回带类型标签的页面块 + 章节树。

    结构识别采用「检测器链」降级策略：
      L1 书签 -> L2 编号模式 -> L3 字号分档 -> L4 兜底平铺。
    每级检测器输出质量分，低于阈值自动降级到下一级。
    """
    profile = profile or BookProfile()
    doc = fitz.open(file_path)

    lines = _extract_lines(doc)
    outline = _parse_outline(doc)

    # 识别「文本高度重复」的页（封面/装饰页），全局标记为噪声
    repetitive_pages = _detect_repetitive_pages(lines)

    chain = _build_detection_chain(lines, outline, doc.page_count, profile)
    selected = _select_detection(chain)

    blocks: List[PageBlock] = []
    for ln in lines:
        if ln.page in repetitive_pages:
            kind = "noise"
        else:
            kind = selected.label(ln)
        blocks.append(PageBlock(
            text=ln.text,
            page=ln.page,
            kind=kind,
            font_size=ln.font_size,
            y=ln.y,
            section=selected.section_of(ln.page),
            chapter=selected.chapter_of(ln.page),
        ))

    total_chars = sum(len(b.text) for b in blocks if b.kind in ("body", "section", "chapter"))

    detected = {
        "method": selected.method,
        "quality": round(selected.quality, 3),
        **selected.info,
        "chain_qualities": {d.method: round(d.quality, 3) for d in chain},
        "repetitive_pages": sorted(repetitive_pages),
    }

    return ParsedBook(
        source=file_path,
        pages=doc.page_count,
        total_chars=total_chars,
        blocks=blocks,
        profile=profile,
        detected=detected,
        outline=outline,
        used_outline=(selected.method == "outline"),
    )
