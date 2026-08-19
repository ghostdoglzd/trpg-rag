# -*- coding: utf-8 -*-
"""检索服务：对外的检索能力封装（Python API）。

对外提供数据面接口（供 LLM/主持客户端/其他 MCP 调用）：
  - retrieve: 混合检索（核心）
  - retrieve_rule: 精确查规则
  - retrieve_quote: 查原文引用（含出处）
  - retrieve_dicts: 返回 dict（供序列化）

该层是「统一业务逻辑」，CLI/HTTP/MCP 都是它的薄壳。
"""
from typing import List, Optional

from config import ContentType, RAGConfig
from core.retriever import RetrieveResult, get_retriever


class RetrieveService:
    """检索服务。"""

    def __init__(self, config: RAGConfig,
                 content_type: str = ContentType.RULEBOOK):
        self.config = config
        self.content_type = content_type
        # 默认规则书（可通过 set_book 切换）
        self._default_book: Optional[str] = None

    def set_default_book(self, book_name: str) -> None:
        """设置默认检索的规则书。"""
        self._default_book = book_name

    def _resolve_book(self, book_name: Optional[str]) -> str:
        """解析实际使用的规则书（未指定则用默认）。"""
        name = book_name or self._default_book
        if not name:
            raise ValueError("未指定规则书，请提供 book_name 或先 set_default_book")
        return name

    def retrieve(
        self,
        query: str,
        book_name: Optional[str] = None,
        top_k: Optional[int] = None,
        mode: str = "rule",
        visible_filter=None,
        context_k: int = 0,
    ) -> List[RetrieveResult]:
        """混合检索（核心接口）。

        Args:
            query: 查询文本
            book_name: 规则书名（默认用默认书）
            top_k: 返回条数
            mode: rule/judge/quote/narrative
            visible_filter: 可见性过滤器（模组用）。None=全量可见。
            context_k: 相邻上下文扩展数。>0 时对每个命中 chunk 追加相邻
                上下文块（模组=同场景相邻；规则书=同章节相邻），避免单块
                信息不足导致的规则/剧情上下文割裂。

        Returns:
            List[RetrieveResult]
        """
        name = self._resolve_book(book_name)
        retriever = get_retriever(self.config, name, self.content_type)
        return retriever.retrieve(query, top_k=top_k, mode=mode,
                                  visible_filter=visible_filter,
                                  context_k=context_k)

    def retrieve_dicts(
        self,
        query: str,
        book_name: Optional[str] = None,
        top_k: Optional[int] = None,
        mode: str = "rule",
        visible_filter=None,
        context_k: int = 0,
    ) -> List[dict]:
        """检索并返回 dict 列表（便于序列化）。"""
        results = self.retrieve(query, book_name, top_k, mode, visible_filter,
                                context_k)
        return [r.to_dict() for r in results]

    # ---- 便捷方法 ----
    def retrieve_rule(
        self, query: str, book_name: Optional[str] = None, top_k: int = 5
    ) -> List[dict]:
        """精确查规则（rule 模式）。"""
        return self.retrieve_dicts(query, book_name, top_k, mode="rule")

    def retrieve_quote(
        self, query: str, book_name: Optional[str] = None, top_k: int = 3
    ) -> List[dict]:
        """查原文引用（quote 模式，更注重出处）。"""
        return self.retrieve_dicts(query, book_name, top_k, mode="quote")

    def list_books(self) -> List[str]:
        """列出当前内容类型下可用的规则书/模组。"""
        from core.indexer import list_books
        return list(list_books(self.config, self.content_type).keys())
