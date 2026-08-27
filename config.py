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
from pathlib import Path
from typing import Optional


# ---------------------------------------------------------------------------
# 内容类型：区分「规则书」与「模组」两类 RAG 素材
# ---------------------------------------------------------------------------
class ContentType:
    """RAG 素材的内容类型，决定其在 data/ 与 faiss_index/ 下的存放子目录。

    当前仓库已启用「规则书」，并为「模组」预留目录与能力接口。
    """
    RULEBOOK = "rulebook"      # 规则书 → data/rulebooks/ 与 faiss_index/rulebooks/
    MODULE = "module"          # 模组   → data/modules/   与 faiss_index/modules/

    # 内容类型 → data/ 下子目录名
    _DATA_SUBDIR = {RULEBOOK: "rulebooks", MODULE: "modules"}
    # 内容类型 → faiss_index/ 下子目录名
    _INDEX_SUBDIR = {RULEBOOK: "rulebooks", MODULE: "modules"}

    @classmethod
    def data_subdir(cls, content_type: str) -> str:
        """内容类型对应的 data/ 子目录名（如 "rulebooks"）。"""
        return cls._DATA_SUBDIR.get(content_type, cls._DATA_SUBDIR[cls.RULEBOOK])

    @classmethod
    def index_subdir(cls, content_type: str) -> str:
        """内容类型对应的 faiss_index/ 子目录名（如 "rulebooks"）。"""
        return cls._INDEX_SUBDIR.get(content_type, cls._INDEX_SUBDIR[cls.RULEBOOK])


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
    # 在线 API 超时（秒）。检索时 embedding 是网络调用，加超时避免
    # 首次/网络慢时无限阻塞请求线程（对应「首次检索卡顿」排查）。
    timeout: float = 15.0
    max_retries: int = 1                             # 网络失败重试次数（降低阻塞累积）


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


# ---------------------------------------------------------------------------
# 项目根目录与路径规范化
# ---------------------------------------------------------------------------
# config.py 位于项目根目录（TRPG-RAG/），以此为锚点推导项目根，
# 使 data/、faiss_index/ 等相对目录的定位不再依赖「当前工作目录」（CWD）。
PROJECT_ROOT = Path(__file__).resolve().parent


def resolve_project_path(p) -> Path:
    """把传入路径解析为绝对路径。

    相对路径一律基于 PROJECT_ROOT（项目根）解析，而非当前工作目录，
    保证无论从何处调用/运行，指向的都是同一份文件。
    """
    path = Path(str(p).strip())
    if path.is_absolute():
        return path
    return (PROJECT_ROOT / path)


def to_project_rel_str(p) -> str:
    """把路径转成规范的存储字符串（_books.json 中 source_pdf 的统一格式）。

    统一为「相对项目根 + 正斜杠」：data/rulebooks/xxx.pdf 或
    data/modules/<模组名>/xxx.pdf。
    """
    path = resolve_project_path(p)
    try:
        rel = path.resolve().relative_to(PROJECT_ROOT.resolve())
    except ValueError:
        return str(path).replace("\\", "/")
    return rel.as_posix()


@dataclass
class RAGConfig:
    """RAG 系统总配置（通用，不绑定具体规则书）。

    路径分层：
      data_dir  / index_dir 为顶层根目录；
      实际存放按内容类型分到子目录，如 data/rulebooks/、faiss_index/modules/。
    """
    # 路径（顶层根目录）
    data_dir: str = "data"          # 素材根目录（含 rulebooks/ 与 modules/）
    index_dir: str = "faiss_index"  # 索引根目录（含 rulebooks/ 与 modules/）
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
        # 数据/索引目录：支持环境变量覆盖，并基于项目根绝对化，
        # 使 data/、faiss_index/ 的定位与「当前工作目录」解耦。
        self.data_dir = os.getenv("RAG_DATA_DIR", self.data_dir)
        self.index_dir = os.getenv("RAG_INDEX_DIR", self.index_dir)
        self.data_dir = str(resolve_project_path(self.data_dir))
        self.index_dir = str(resolve_project_path(self.index_dir))

    # ---- 目录解析（按内容类型）----
    def data_subdir(self, content_type: str = ContentType.RULEBOOK) -> Path:
        """某内容类型的素材目录，如 data/rulebooks/。"""
        return Path(self.data_dir) / ContentType.data_subdir(content_type)

    def index_subdir(self, content_type: str = ContentType.RULEBOOK) -> Path:
        """某内容类型的索引根目录，如 faiss_index/rulebooks/。"""
        return Path(self.index_dir) / ContentType.index_subdir(content_type)

    def book_index_dir(self, content_type: str, safe_name: str) -> Path:
        """某内容类型下、某本书的索引目录，如 faiss_index/rulebooks/<safe_name>/。"""
        return self.index_subdir(content_type) / safe_name

    # ---- 规则书 profile 管理 ----
    def get_book_profile(self, book_name: str) -> BookProfile:
        """获取某本规则书的特征描述；不存在则返回空 profile（触发自动探测）。"""
        return self.books.get(book_name, BookProfile(name=book_name))

    def register_book(self, profile: BookProfile) -> None:
        """注册一本规则书的特征描述。"""
        self.books[profile.name] = profile


# 默认全局配置实例
DEFAULT_CONFIG = RAGConfig()
