# -*- coding: utf-8 -*-
"""MCP Server：把规则书 RAG 能力封装为 MCP 工具，供 LLM/主持客户端调用。

启动: python -m interfaces.mcp_server  (stdio 传输)

暴露工具:
  rule_list_indexes   - 列出已建索引的规则书
  rule_build_index    - 上传规则书构建索引（返回 task_id）
  rule_build_status   - 查询构建进度
  rule_book_info      - 查询规则书信息
  rule_delete_index   - 删除索引
  rule_retrieve       - 混合检索（核心，供 LLM 调用）
  rule_quote          - 查原文引用（含出处）

该文件是 service 层的「MCP 薄壳」，业务逻辑在 service/。
"""
import sys
import json
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from dotenv import load_dotenv
load_dotenv()

from mcp.server.fastmcp import FastMCP

from config import DEFAULT_CONFIG
from service.index_manager import IndexManager
from service.retrieve_service import RetrieveService

# 全局服务实例
_manager = IndexManager(DEFAULT_CONFIG)
_service = RetrieveService(DEFAULT_CONFIG)

# 创建 FastMCP 服务
mcp = FastMCP("trpg-rag")


# ---- 管理工具 ----
@mcp.tool()
def rule_list_indexes() -> str:
    """列出所有已建索引的规则书，返回书名和 chunk 数。"""
    return json.dumps({"books": _manager.list_indexes()}, ensure_ascii=False)


@mcp.tool()
def rule_build_index(file_path: str, book_name: str) -> str:
    """上传规则书构建索引，返回 task_id。参数: file_path=PDF路径, book_name=规则书名。"""
    if not Path(file_path).exists():
        return json.dumps({"error": f"文件不存在: {file_path}"})
    task_id = _manager.build_index(file_path, book_name)
    return json.dumps({"task_id": task_id, "status": "pending"})


@mcp.tool()
def rule_build_status(task_id: str) -> str:
    """查询索引构建任务进度。参数: task_id。"""
    status = _manager.build_status(task_id)
    if not status:
        return json.dumps({"error": "任务不存在"})
    return json.dumps(status, ensure_ascii=False)


@mcp.tool()
def rule_book_info(book_name: str) -> str:
    """查询某本规则书的信息。参数: book_name。"""
    info = _manager.get_book_info(book_name)
    if not info:
        return json.dumps({"error": "未找到该规则书"})
    return json.dumps(info, ensure_ascii=False)


@mcp.tool()
def rule_delete_index(book_name: str) -> str:
    """删除某本规则书的索引。参数: book_name。"""
    ok = _manager.delete_index(book_name)
    return json.dumps({"deleted": ok})


# ---- 检索工具 ----
@mcp.tool()
def rule_retrieve(query: str, book: str = "", top_k: int = 5, mode: str = "rule") -> str:
    """在规则书中混合检索规则。参数: query=查询文本, book=规则书名(可选),
    top_k=返回条数, mode=rule/judge/quote/narrative。
    返回含出处(章节/页码)的规则片段。这是 GM 主持和规则问答的核心工具。"""
    if not query:
        return json.dumps({"error": "query 不能为空"})
    try:
        results = _service.retrieve_dicts(
            query, book_name=book or None, top_k=top_k, mode=mode
        )
        return json.dumps({"query": query, "results": results}, ensure_ascii=False)
    except Exception as e:
        return json.dumps({"error": str(e)})


@mcp.tool()
def rule_quote(query: str, book: str = "", top_k: int = 3) -> str:
    """精确查规则原文，返回带出处(章节/页码)的原文引用。参数: query, book, top_k。
    用于 GM 需要出示规则原文的场景。"""
    if not query:
        return json.dumps({"error": "query 不能为空"})
    try:
        results = _service.retrieve_quote(
            query, book_name=book or None, top_k=top_k
        )
        return json.dumps({"query": query, "results": results}, ensure_ascii=False)
    except Exception as e:
        return json.dumps({"error": str(e)})


if __name__ == "__main__":
    mcp.run(transport="stdio")
