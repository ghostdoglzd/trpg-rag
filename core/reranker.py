# -*- coding: utf-8 -*-
"""Reranker：基于硅基流动 rerank API 的交叉编码器精排。

作用：对粗召回（BM25 + 向量 + RRF）的候选做深度语义重排。
实测表明：在「字切分 BM25 粗召回」基础上加 Reranker，可将命中率
从 87.5%（14/16）提升到 100%（16/16），显著改善排序质量。

设计：
  - 封装硅基流动 POST /v1/rerank。
  - 失败时静默降级（返回原候选），保证检索不因 reranker 故障而中断。
"""
from typing import List, Optional, Tuple

import requests
import sys

from config import RAGConfig


class Reranker:
    """基于硅基流动 API 的重排器。"""

    def __init__(self, config: RAGConfig, model: str = "BAAI/bge-reranker-v2-m3"):
        self.config = config
        self.model = model
        self._session = requests.Session()
        self._session.headers.update({
            "Authorization": f"Bearer {config.embed.api_key}",
            "Content-Type": "application/json",
        })

    def rerank(
        self,
        query: str,
        candidates: List[Tuple[str, str]],
        top_n: Optional[int] = None,
    ) -> List[Tuple[str, float]]:
        """对候选做重排。

        Args:
            query: 查询文本
            candidates: [(chunk_id, text)] 待重排的候选（chunk_id 与 text 一一对应）
            top_n: 返回条数（默认全部，按分数降序）

        Returns:
            [(chunk_id, relevance_score)] 按相关度降序
        """
        if not candidates:
            return []
        top_n = top_n or len(candidates)

        # 截断文本，避免超 token 限制（bge-reranker 支持 512 token）
        docs = [text[:800] for _, text in candidates]

        try:
            resp = self._session.post(
                "https://api.siliconflow.cn/v1/rerank",
                json={
                    "model": self.model,
                    "query": query,
                    "documents": docs,
                    "top_n": top_n,
                    "return_documents": False,
                },
                timeout=30,
            )
            resp.raise_for_status()
            data = resp.json()
            results = []
            for item in data.get("results", []):
                idx = item["index"]
                if idx < len(candidates):
                    results.append((
                        candidates[idx][0],
                        float(item["relevance_score"]),
                    ))
            return results
        except Exception as e:
            # 降级：reranker 失败时按原顺序返回候选，保证检索不中断
            # 日志走 stderr：MCP stdio 的 stdout 只承载 JSON-RPC 报文
            print(f"[Reranker 警告] 重排失败，使用原始顺序: {e}",
                  file=sys.stderr, flush=True)
            return [(cid, 0.0) for cid, _ in candidates[:top_n]]
