# -*- coding: utf-8 -*-
"""索引管理器：规则书索引的生命周期管理（Python API）。

对外提供管理面接口（供前端/集成系统/CLI/MCP/HTTP 调用）：
  - list_indexes: 列出已建索引的规则书
  - build_index: 上传规则书构建索引（异步，返回任务 id）
  - build_status: 查询构建进度
  - delete_index: 删除某本规则书索引
  - get_book_info: 查询规则书元信息
  - load_retriever: 获取某本规则书的检索器

该层是「统一业务逻辑」，所有上层接口（CLI/HTTP/MCP）都是它的薄壳。
"""
import json
import threading
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

from config import ContentType, RAGConfig, resolve_project_path
from core.chunker import ChunkResult, chunk_book
from core.indexer import IndexBuilder, list_books, to_safe_dir_name
from core.pdf_loader import BookProfile, parse_pdf
from core.retriever import Retriever, clear_retriever_cache, get_retriever


# ---------------------------------------------------------------------------
# 构建任务
# ---------------------------------------------------------------------------

@dataclass
class BuildTask:
    """一个索引构建任务。"""
    task_id: str
    book_name: str
    file_path: str
    status: str = "pending"      # pending/running/done/failed
    progress: float = 0.0        # 0.0 ~ 1.0
    error: Optional[str] = None
    result: Optional[dict] = None


# ---------------------------------------------------------------------------
# 索引管理器
# ---------------------------------------------------------------------------

class IndexManager:
    """规则书/模组索引生命周期管理。

    content_type 决定其归属目录（rulebooks/modules），
    便于后续扩展模组模块而保持规则书逻辑不变。
    """

    def __init__(self, config: RAGConfig, profile: Optional[BookProfile] = None,
                 content_type: str = ContentType.RULEBOOK):
        self.config = config
        self.profile = profile
        self.content_type = content_type
        self._builder = IndexBuilder(config, content_type=content_type)
        self._tasks: Dict[str, BuildTask] = {}

    # ---- 管理面 ----
    def list_indexes(self) -> List[dict]:
        """列出当前内容类型下所有已建索引的规则书/模组。"""
        books = list_books(self.config, self.content_type)
        return [
            {
                "name": name,
                "type": info.get("type", self.content_type),
                "chunks": info["chunks"],
                "parents": info["parents"],
                "dir": info["dir"],
            }
            for name, info in books.items()
        ]

    def get_book_info(self, book_name: str) -> Optional[dict]:
        """查询某本规则书/模组的信息。"""
        books = list_books(self.config, self.content_type)
        if book_name not in books:
            return None
        info = books[book_name]
        # 补充更多信息
        book_dir = self.config.book_index_dir(
            self.content_type, info["dir"])
        return {
            "name": book_name,
            "type": info.get("type", self.content_type),
            "chunks": info["chunks"],
            "parents": info["parents"],
            "dir": info["dir"],
            "has_faiss": (book_dir / "faiss.index").exists(),
            "has_bm25": (book_dir / "bm25.json").exists(),
        }

    def delete_index(self, book_name: str, delete_pdf: bool = True) -> bool:
        """删除某本规则书/模组的索引。

        Args:
            book_name: 规则书名
            delete_pdf: 是否同时删除源素材目录中的 PDF（默认 True）

        Returns:
            是否成功
        """
        import shutil
        books = list_books(self.config, self.content_type)
        if book_name not in books:
            return False

        # 删除索引目录
        book_dir = self.config.book_index_dir(
            self.content_type, books[book_name]["dir"])
        if book_dir.exists():
            shutil.rmtree(book_dir)

        # 一并删除源素材目录中的 PDF
        if delete_pdf:
            source_pdf = books[book_name].get("source_pdf", "")
            if not source_pdf:
                # 兜底：旧索引未记录 source_pdf，尝试按书名匹配源素材目录中的 PDF
                source_pdf = self._find_pdf_by_book_name(book_name)
            if source_pdf:
                pdf_path = resolve_project_path(source_pdf)
                try:
                    if pdf_path.exists():
                        pdf_path.unlink()
                except Exception:
                    pass  # 原文删除失败不影响索引删除

        # 从元信息中移除
        del books[book_name]
        meta_path = self.config.index_subdir(self.content_type) / "_books.json"
        meta_path.write_text(json.dumps(books, ensure_ascii=False, indent=2),
                             encoding="utf-8")
        # 清理缓存（避免读到旧索引）
        clear_retriever_cache(book_name, self.content_type)
        return True

    def _find_pdf_by_book_name(self, book_name: str) -> str:
        """按书名在源素材目录下查找对应的 PDF（兜底逻辑）。

        优先匹配 data/<内容类型>/{书名}.pdf；否则匹配文件名含书名的 PDF。
        """
        data_dir = resolve_project_path(self.config.data_subdir(self.content_type))
        if not data_dir.exists():
            return ""
        # 优先精确匹配
        exact = data_dir / f"{book_name}.pdf"
        if exact.exists():
            return str(exact)
        # 模糊匹配文件名含书名
        for pdf in data_dir.glob("*.pdf"):
            if book_name in pdf.stem:
                return str(pdf)
        return ""

    # ---- 构建（异步）----
    def build_index(self, file_path: str, book_name: str) -> str:
        """提交构建任务（异步），返回 task_id。

        上传规则书后调用此方法，后台线程解析->分块->建索引。
        """
        file_path = str(resolve_project_path(file_path))
        task_id = uuid.uuid4().hex[:12]
        task = BuildTask(task_id=task_id, book_name=book_name, file_path=file_path)
        self._tasks[task_id] = task

        thread = threading.Thread(
            target=self._run_build, args=(task,), daemon=True
        )
        thread.start()
        return task_id

    def _run_build(self, task: BuildTask) -> None:
        """后台执行构建。"""
        task.status = "running"
        try:
            # 解析
            parsed = parse_pdf(task.file_path, profile=self.profile)
            task.progress = 0.4
            # 分块
            chunk_result: ChunkResult = chunk_book(parsed)
            task.progress = 0.6
            # 建索引（记录源 PDF 路径，供删除时清理原文）
            result = self._builder.build(
                task.book_name, chunk_result, source_pdf=task.file_path
            )
            task.progress = 1.0
            task.status = "done"
            task.result = result
        except Exception as e:
            task.status = "failed"
            task.error = str(e)

    def build_index_sync(self, file_path: str, book_name: str) -> dict:
        """同步构建索引（阻塞直到完成或失败）。

        适用于 CLI 等「用户等结果」的场景，避免后台线程在进程退出时被强杀。

        Args:
            file_path: PDF 路径
            book_name: 规则书名

        Returns:
            {"status": "done"|"failed", "result": dict|None, "error": str|None}
        """
        file_path = str(resolve_project_path(file_path))
        task = BuildTask(
            task_id="sync", book_name=book_name, file_path=file_path,
            status="running",
        )
        self._run_build(task)
        return {
            "status": task.status,
            "result": task.result,
            "error": task.error,
        }

    def build_status(self, task_id: str) -> Optional[dict]:
        """查询构建任务进度。"""
        task = self._tasks.get(task_id)
        if task is None:
            return None
        return {
            "task_id": task.task_id,
            "book_name": task.book_name,
            "status": task.status,
            "progress": task.progress,
            "error": task.error,
            "result": task.result,
        }

    # ---- 检索器 ----
    def load_retriever(self, book_name: str) -> Retriever:
        """获取某本规则书/模组的检索器（带缓存）。"""
        return get_retriever(self.config, book_name, self.content_type)

    def list_tasks(self) -> List[dict]:
        """列出所有构建任务。"""
        return [
            {
                "task_id": t.task_id,
                "book_name": t.book_name,
                "status": t.status,
                "progress": t.progress,
            }
            for t in self._tasks.values()
        ]
