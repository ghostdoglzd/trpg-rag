# -*- coding: utf-8 -*-
"""索引构建：把 chunk 向量化 + 存入 FAISS + 构建 BM25 索引。

设计目标：适配「任意 TRPG 规则书」，支持多规则书独立索引。

存储结构（每本规则书一个目录，位于 index_dir/<内容类型>/<safe_name>/）：
  - faiss.index   : FAISS 向量索引（持久化）
  - chunks.json   : chunk 的 id / text / metadata（与 FAISS 行号对应）
  - bm25.json     : BM25 索引（纯 Python，JSON 持久化）
  - meta.json     : 规则书元信息

内容类型（rulebook/module）决定索引存放在 faiss_index/rulebooks/ 还是
faiss_index/modules/ 下；各自维护独立的 _books.json 注册表。

注：向量存储选用 FAISS（Windows 兼容性好、稳定）。
    （曾尝试 chromadb，但其 hnswlib 在 Windows 上大批量 add 会段错误，故弃用。）
"""
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import numpy as np
from rank_bm25 import BM25Okapi

from config import (
    ContentType, EmbedConfig, RAGConfig,
    resolve_project_path, to_project_rel_str,
)
from core.chunker import Chunk, ChunkResult


# ---------------------------------------------------------------------------
# 目录命名
# ---------------------------------------------------------------------------

def to_safe_dir_name(name: str) -> str:
    """把规则书名转成安全的目录名（用于 FAISS 索引目录）。"""
    ascii_part = re.sub(r"[^a-zA-Z0-9._-]+", "_", name).strip("._-")
    has_non_ascii = any(ord(ch) > 127 for ch in name)
    if has_non_ascii:
        import hashlib
        h = hashlib.md5(name.encode("utf-8")).hexdigest()[:10]
        base = ascii_part[:40] if ascii_part else "book"
        return f"{base}_{h}"
    if len(ascii_part) >= 3 and re.match(r"^[a-zA-Z0-9]", ascii_part):
        return ascii_part
    import hashlib
    h = hashlib.md5(name.encode("utf-8")).hexdigest()[:10]
    base = ascii_part[:40] if ascii_part else "book"
    return f"{base}_{h}"


def _safe_book_name(name: str) -> str:
    """把书名转成安全的文件名（用于 data/ 下源 PDF 的落盘命名）。"""
    return re.sub(r'[\\/:*?"<>|]', "_", name.strip())


def normalize_source_pdf(config: RAGConfig, content_type: str,
                         book_name: str, source_pdf: Optional[str]) -> str:
    """把源 PDF 统一归档到项目的约定存储位置，返回规范的 source_pdf 字符串。

    项目统一存储约定（_books.json 的 source_pdf 一律为相对项目根 + 正斜杠）：
      规则书 → data/rulebooks/<原文件名>.pdf
      模组   → data/modules/<书名>/<原文件名>.pdf

    - 源文件已在约定位置：不动，直接返回规范路径；
    - 源文件不在约定位置：移动（归档）到约定位置后再返回；
    - 源文件不存在或为空：返回 ""。
    """
    if not source_pdf:
        return ""
    src = resolve_project_path(source_pdf)
    if not src.exists():
        return ""
    data_root = resolve_project_path(config.data_dir)
    if content_type == ContentType.MODULE:
        dest_dir = data_root / "modules" / _safe_book_name(book_name)
    else:
        dest_dir = data_root / "rulebooks"
    dest = dest_dir / src.name
    if dest.resolve() != src.resolve():
        dest_dir.mkdir(parents=True, exist_ok=True)
        if dest.exists():
            dest.unlink()
        import shutil
        shutil.move(str(src), str(dest))
    return to_project_rel_str(dest)


# ---------------------------------------------------------------------------
# BM25 索引
# ---------------------------------------------------------------------------

def _tokenize(text: str) -> List[str]:
    """中文/英文分词。

    对中文按「字」切分（单字 unigram），英文/数字按词保留。
    实测表明：对中文规则书，字级切分的 BM25 召回比 jieba 词级更稳
    （8/10 vs 7/10），故不使用 jieba。精准度提升应依赖 Reranker。
    """
    return re.findall(r"[a-zA-Z0-9]+|[\u4e00-\u9fff]", text.lower())


@dataclass
class BM25Index:
    """BM25 索引，持久化到 JSON。"""
    chunk_ids: List[str]
    corpus: List[List[str]]
    bm25: Optional[BM25Okapi] = None

    def __post_init__(self):
        if self.corpus:
            self.bm25 = BM25Okapi(self.corpus)

    def search(self, query: str, top_k: int = 10) -> List[tuple]:
        """返回 [(chunk_id, score)] 按分数降序。"""
        if self.bm25 is None:
            return []
        tokens = _tokenize(query)
        scores = self.bm25.get_scores(tokens)
        ranked = sorted(zip(self.chunk_ids, scores), key=lambda x: -x[1])[:top_k]
        return [(cid, float(s)) for cid, s in ranked]

    def to_dict(self) -> dict:
        return {"chunk_ids": self.chunk_ids, "corpus": self.corpus}

    @classmethod
    def from_dict(cls, d: dict) -> "BM25Index":
        return cls(chunk_ids=d["chunk_ids"], corpus=d["corpus"])

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> Optional["BM25Index"]:
        if not path.exists():
            return None
        return cls.from_dict(json.loads(path.read_text(encoding="utf-8")))


# ---------------------------------------------------------------------------
# 嵌入（硅基流动 SiliconFlow，兼容 OpenAI 接口）
# ---------------------------------------------------------------------------

def _build_embeddings(embed_cfg: EmbedConfig):
    """构建嵌入对象（惰性导入）。

    在线 API 调用带超时（config.embed.timeout）与重试上限，避免首次
    检索/网络抖动时无限阻塞请求线程（对应「首次 rule_retrieve 卡顿」排查）。
    """
    from langchain_openai import OpenAIEmbeddings
    return OpenAIEmbeddings(
        model=embed_cfg.model,
        api_key=embed_cfg.api_key,
        base_url=embed_cfg.base_url,
        request_timeout=getattr(embed_cfg, "timeout", 15.0),
        max_retries=getattr(embed_cfg, "max_retries", 1),
    )


def _to_float32(embeddings: List[List[float]]) -> np.ndarray:
    """嵌入向量转 float32 numpy 数组（FAISS 要求）。"""
    return np.array(embeddings, dtype=np.float32)


# ---------------------------------------------------------------------------
# 索引构建器（FAISS）
# ---------------------------------------------------------------------------

class IndexBuilder:
    """负责把一本规则书的分块结果写入 FAISS + BM25。"""

    def __init__(self, config: RAGConfig,
                 content_type: str = ContentType.RULEBOOK):
        self.config = config
        self.content_type = content_type

    def _book_dir(self, book_name: str) -> Path:
        return self.config.book_index_dir(self.content_type, to_safe_dir_name(book_name))

    def build(self, book_name: str, chunk_result: ChunkResult,
              source_pdf: Optional[str] = None) -> dict:
        """为某本规则书构建索引。

        Args:
            book_name: 规则书人类可读名称
            chunk_result: 分块结果
            source_pdf: 源 PDF 路径（记录到元信息，供删除时清理原文）
        """
        import faiss

        # 统一源 PDF 的存储位置（归档到 data/<内容类型>/ 约定目录），
        # 保证 _books.json 记录的 source_pdf 与实际存储地址一致。
        source_pdf = normalize_source_pdf(
            self.config, self.content_type, book_name, source_pdf)

        book_dir = self._book_dir(book_name)
        book_dir.mkdir(parents=True, exist_ok=True)

        # 所有 chunk（父文档 + 子 chunk）都入向量库，但 BM25 只用子 chunk
        all_chunks = chunk_result.parents + chunk_result.chunks

        # 生成嵌入（分批调用 API）
        embeddings_obj = _build_embeddings(self.config.embed)
        batch = self.config.embed.batch_size
        all_vectors: List[List[float]] = []
        documents = [c.text for c in all_chunks]
        for i in range(0, len(documents), batch):
            emb = embeddings_obj.embed_documents(documents[i:i + batch])
            all_vectors.extend(emb)

        # 构建 FAISS 索引（内积，配合 L2 归一化 = 余弦相似度）
        vecs = _to_float32(all_vectors)
        faiss.normalize_L2(vecs)
        dim = vecs.shape[1]
        index = faiss.IndexFlatIP(dim)
        index.add(vecs)

        # 保存 FAISS 索引
        faiss.write_index(index, str(book_dir / "faiss.index"))

        # 保存 chunk 元数据（与 FAISS 行号一一对应）
        parent_ids = {p.id for p in chunk_result.parents}
        chunk_records = []
        for c in all_chunks:
            rec = {
                "id": c.id,
                "text": c.text,
                "page": c.page,
                "chapter": c.chapter or "",
                "section": c.section or "",
                "parent_id": c.parent_id or "",
                "is_parent": c.id in parent_ids,
            }
            # 携带额外元数据（模组等特殊内容类型：scene/stage/conditions 等）
            if c.meta:
                rec["meta"] = c.meta
            chunk_records.append(rec)
        (book_dir / "chunks.json").write_text(
            json.dumps(chunk_records, ensure_ascii=False), encoding="utf-8"
        )

        # 构建 BM25 索引（仅子 chunk）
        bm25 = BM25Index(
            chunk_ids=[c.id for c in chunk_result.chunks],
            corpus=[_tokenize(c.text) for c in chunk_result.chunks],
        )
        bm25.save(book_dir / "bm25.json")

        # 记录规则书元信息
        self._save_book_meta(book_name, chunk_result, source_pdf=source_pdf)

        return {
            "collection": to_safe_dir_name(book_name),
            "chunks": len(chunk_result.chunks),
            "parents": len(chunk_result.parents),
            "total_vectors": len(all_chunks),
            "dir": str(book_dir),
        }

    def _save_book_meta(self, book_name: str, chunk_result: ChunkResult,
                        source_pdf: Optional[str] = None) -> None:
        """保存规则书元信息（书名 -> 目录名 映射等），写入对应内容类型的注册表。"""
        meta_path = self.config.index_subdir(self.content_type) / "_books.json"
        if meta_path.exists():
            books = json.loads(meta_path.read_text(encoding="utf-8"))
        else:
            books = {}
        books[book_name] = {
            "type": self.content_type,
            "dir": to_safe_dir_name(book_name),
            "chunks": len(chunk_result.chunks),
            "parents": len(chunk_result.parents),
            "source_pdf": source_pdf or "",  # 源 PDF 路径（删除时清理原文用）
        }
        meta_path.parent.mkdir(parents=True, exist_ok=True)
        meta_path.write_text(json.dumps(books, ensure_ascii=False, indent=2),
                             encoding="utf-8")


def list_books(config: RAGConfig,
               content_type: str = ContentType.RULEBOOK) -> dict:
    """列出某内容类型下所有已建索引的规则书/模组。"""
    meta_path = config.index_subdir(content_type) / "_books.json"
    if not meta_path.exists():
        return {}
    return json.loads(meta_path.read_text(encoding="utf-8"))
