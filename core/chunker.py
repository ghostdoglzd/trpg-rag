# -*- coding: utf-8 -*-
"""分块器：把解析出的结构化块组装成可入库的 Chunk。

设计目标：适配「任意 TRPG 规则书」。
核心策略：以「小节（section）」为天然边界，小节内正文按长度切分。
  - 一个小节尽量是 1~N 个 chunk，不跨小节切割。
  - 每个 chunk 携带元数据：章节(chapter)、小节(section)、页码(page)。
  - 建立父子关系：父 = 章节，子 = 小节 chunk（供父子文档检索）。
"""
from dataclasses import dataclass, field
from typing import List, Optional

from config import ChunkConfig
from core.pdf_loader import PageBlock, ParsedBook


@dataclass
class Chunk:
    """一个可入库的文本块。"""
    text: str                      # 块文本（含标题前缀）
    page: int                      # 起始页码
    chapter: Optional[str] = None  # 所属章节标题
    section: Optional[str] = None  # 所属小节标题
    parent_id: Optional[str] = None  # 父文档 id（章节级 chunk）
    id: str = ""                   # 唯一 id（由 chunker 分配）
    meta: dict = field(default_factory=dict)  # 额外元数据（模组等特殊内容类型用）

    @property
    def metadata(self) -> dict:
        return {
            "page": self.page,
            "chapter": self.chapter or "",
            "section": self.section or "",
            "parent_id": self.parent_id or "",
        }


@dataclass
class ChunkResult:
    """分块结果。"""
    chunks: List[Chunk] = field(default_factory=list)
    parents: List[Chunk] = field(default_factory=list)  # 章节级父文档


def _is_content(kind: str) -> bool:
    """判断块类型是否属于正文内容（可入 chunk）。"""
    return kind in ("body", "section", "chapter")


def _split_long_text(text: str, config: ChunkConfig) -> List[str]:
    """把过长的正文按分隔符优先递归切分。"""
    if len(text) <= config.chunk_size:
        return [text] if text.strip() else []

    # 优先在分隔符处切
    best = None
    for sep in config.separators:
        idx = text.rfind(sep, 0, config.chunk_size)
        if idx > config.chunk_size * 0.3:  # 切点不能太靠前
            best = idx
            break
    if best is None:
        best = config.chunk_size

    head = text[:best].strip()
    tail = text[best:].strip()
    parts = [head] if head else []
    parts.extend(_split_long_text(tail, config))
    return parts


def chunk_book(book: ParsedBook, config: Optional[ChunkConfig] = None) -> ChunkResult:
    """把解析结果分块。

    Args:
        book: parse_pdf 的解析结果
        config: 分块配置

    逻辑：单次遍历，动态维护「当前章节 / 当前小节」，
    遇到 chapter 标题即建立父文档，遇到 section 标题开启新小节，
    正文累积到 buffer，满 chunk_size 或遇下一标题时 flush 成子 chunk。
    """
    config = config or ChunkConfig()
    result = ChunkResult()

    # 过滤出内容块（排除 noise/toc）
    content_blocks = [b for b in book.blocks if _is_content(b.kind)]

    current_chapter: Optional[str] = None
    current_section: Optional[str] = None
    current_parent: Optional[Chunk] = None
    buf: List[PageBlock] = []

    # 全局唯一 id 计数器（父文档用 pN，子 chunk 用 cN）
    _counter = {"parent": 0, "chunk": 0}

    def flush():
        """把缓冲区正文合并成一个或多个 chunk。"""
        nonlocal buf
        if not buf:
            return
        text = "\n".join(b.text for b in buf)
        start_page = buf[0].page
        for part in _split_long_text(text, config):
            _counter["chunk"] += 1
            result.chunks.append(Chunk(
                id=f"c{_counter['chunk']}",
                text=part,
                page=start_page,
                chapter=current_chapter,
                section=current_section,
                parent_id=current_parent.id if current_parent else None,
            ))
        buf = []

    for b in content_blocks:
        if b.kind == "chapter":
            flush()
            # 开启新章节，建立父文档
            title = (b.chapter or b.text).strip()
            if not title:
                continue
            current_chapter = title
            current_section = None
            _counter["parent"] += 1
            current_parent = Chunk(
                id=f"p{_counter['parent']}",
                text=title, page=b.page, chapter=title, section=None,
            )
            result.parents.append(current_parent)
            continue

        if b.kind == "section":
            flush()
            current_section = (b.section or b.text).strip()
            # 小节标题作为 chunk 开头上下文
            buf.append(PageBlock(
                text=b.text, page=b.page, kind="section",
                font_size=b.font_size, y=b.y,
            ))
            continue

        # body 块
        buf.append(b)

    flush()

    # 无章节结构时，给所有 chunk 一个统一父文档兜底
    if not result.parents and result.chunks:
        first = result.chunks[0]
        _counter["parent"] += 1
        root = Chunk(id=f"p{_counter['parent']}", text="全文",
                     page=first.page, chapter="全文", section=None)
        result.parents.append(root)
        for c in result.chunks:
            c.parent_id = root.id

    return result
