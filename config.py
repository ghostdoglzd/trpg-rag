# -*- coding: utf-8 -*-
"""RAG 系统配置管理。

设计原则：面向「任意 TRPG 规则书」的通用系统。
- 默认配置只包含通用、合理的默认值，不绑定任何具体规则书。
- 每本规则书的结构特征（章节编号格式、页眉噪声等）通过
  `BookProfile` 单独描述，可自动探测或由用户为具体书籍提供。
- 关键参数支持环境变量覆盖。
"""
import os
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class BookProfile:
    """单本规则书的结构特征描述。

    用于告诉解析器「这本规则书长什么样」，使系统能适配任意 TRPG。
    若未显式提供，解析器会尝试自动探测这些特征。
    """
    name: str = ""                              # 规则书名（如 "COC7"）
    # 章节标题识别（可选，None 表示自动探测）
    section_pattern: Optional[str] = None       # 二级标题正则，如 r"^\d+\.\d+"
    chapter_pattern: Optional[str] = None       # 一级标题正则，如 r"^第.+章"
    # 字号参考（可选，None 表示自动探测）
    font_body: Optional[float] = None           # 正文字号
    font_section: Optional[float] = None        # 小节标题字号
    font_chapter: Optional[float] = None        # 章节标题字号
    # 噪声过滤（页眉/页脚，可选，None 表示自动探测）
    header_noise: Optional[tuple] = None        # 每页重复出现的页眉文字
    footer_pattern: Optional[str] = None        # 页码正则，如 r"^\d+$"
    # 结构特征
    has_toc: bool = True                        # 是否含目录页
    table_detect: bool = True                   # 是否检测表格


@dataclass
class ChunkConfig:
    """分块配置（通用默认值，适用于大多数 TRPG 规则书）。"""
    chunk_size: int = 800          # 规则条目的大致长度
    chunk_overlap: int = 120       # 重叠，防止条目被切断
    # 通用分隔符顺序（规则书常见边界优先）
    separators: tuple = (
        "\n\n", "\n", "。", "；", ".", ";", " ", ""
    )


@dataclass
class EmbedConfig:
    """嵌入模型配置（硅基流动 SiliconFlow，兼容 OpenAI 接口）。"""
    model: str = "BAAI/bge-m3"                       # 中文效果好，8192 token
    api_key: Optional[str] = None
    base_url: str = "https://api.siliconflow.cn/v1"
    batch_size: int = 64


@dataclass
class LLMConfig:
    """对话模型配置（DeepSeek，用于后续生成/裁决）。"""
    model: str = "deepseek-chat"
    api_key: Optional[str] = None
    base_url: str = "https://api.deepseek.com"


@dataclass
class RetrievalConfig:
    """检索配置（通用）。"""
    top_k: int = 5
    vector_weight: float = 0.5
    bm25_weight: float = 0.5
    rrf_k: int = 60
    score_threshold: float = 0.3
    # Reranker 精排
    use_rerank: bool = True            # 是否启用 Reranker
    rerank_candidates: int = 20        # 粗召回候选数（送 Reranker 精排）
    # 术语索引（可选，默认关闭；仅在检索召回失效时可能有价值）
    use_term_index: bool = False       # 是否启用术语索引增强


@dataclass
class RAGConfig:
    """RAG 系统总配置（通用，不绑定具体规则书）。"""
    # 路径
    data_dir: str = "data"          # 规则书上传目录
    index_dir: str = "faiss_index"  # 索引持久化目录（FAISS）
    # 子配置
    chunk: ChunkConfig = field(default_factory=ChunkConfig)
    embed: EmbedConfig = field(default_factory=EmbedConfig)
    llm: LLMConfig = field(default_factory=LLMConfig)
    retrieval: RetrievalConfig = field(default_factory=RetrievalConfig)
    # 已注册的规则书特征（key 为书名，value 为 BookProfile）
    books: dict = field(default_factory=dict)

    def __post_init__(self):
        # 环境变量覆盖 API key（通用命名，不绑定特定平台，便于切换多模型/API 来源）
        self.embed.api_key = self.embed.api_key or os.getenv("EMBEDDING_API_KEY")
        self.llm.api_key = self.llm.api_key or os.getenv("LLM_API_KEY")

    # ---- 规则书 profile 管理 ----
    def get_book_profile(self, book_name: str) -> BookProfile:
        """获取某本规则书的特征描述；不存在则返回空 profile（触发自动探测）。"""
        return self.books.get(book_name, BookProfile(name=book_name))

    def register_book(self, profile: BookProfile) -> None:
        """注册一本规则书的特征描述。"""
        self.books[profile.name] = profile


# 默认全局配置实例
DEFAULT_CONFIG = RAGConfig()
