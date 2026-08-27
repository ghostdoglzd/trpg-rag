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

# ---------------------------------------------------------------------------
# 主线程预载重型模块（冷启动死锁修复，见维护报告 P0-1 复测）
# 首次 import faiss 必须发生在主线程（本模块加载时）：
# 若首次 import 发生在后台预热线程，而请求线程同时等待 threading.Lock，
# Windows 上 LoadLibrary（Loader Lock）与锁等待会互锁，
# 表现为「Loading faiss.」后卡死 ~60s → 冷启动首次 rule_retrieve 超时。
# 预热线程/请求线程后续的 import 均为缓存命中，不再触发 DLL 并发加载。
# （langchain_openai 为纯 Python 导入、无 DLL 加载，保持惰性以降低启动耗时；
#   其首次调用发生在预热线程，实测不会触发 Loader Lock 互锁。）
# ---------------------------------------------------------------------------
import faiss  # noqa: F401

from config import DEFAULT_CONFIG, resolve_project_path
from service.index_manager import IndexManager
from service.module_service import ModuleService
from service.retrieve_service import RetrieveService

# 全局服务实例
_manager = IndexManager(DEFAULT_CONFIG)
_service = RetrieveService(DEFAULT_CONFIG)
_module_service = ModuleService(DEFAULT_CONFIG)

# 创建 FastMCP 服务
mcp = FastMCP("trpg-rag")


# 后台预热（不阻塞 stdio 握手/首次请求；daemon 线程随进程退出）
import threading as _threading

# 预热状态（P3-1）：客户端可通过 rule_warmup_status 探测就绪后再发首查
_WARMUP_STATE = {
    "status": "running",   # running / done / failed
    "started_at": "",
    "finished_at": "",
    "error": "",
    "preloaded": [],       # [(content_type, book_name), ...]
}
_WARMUP_STATE_LOCK = _threading.Lock()


def _log_warmup(msg: str) -> None:
    """预热日志一律写 stderr：MCP stdio 的 stdout 只承载 JSON-RPC 报文。"""
    print(f"[warmup] {msg}", file=sys.stderr, flush=True)


def _warmup_indexes() -> None:
    """启动预热：预加载所有已建索引的检索器，并预热 embedding 模型。

    目的：首次 rule_retrieve 卡顿的根因是「冷启动时同步承担 faiss/embedding
    加载成本」（embedding 为在线 API 调用，首次约 6-7s，网络慢时可放大到 30s+）。
    进程启动后后台预加载，使请求到达时检索器与 embedding 已就绪，首次检索不再
    承担冷启动成本。

    并发安全：get_retriever 已加全局锁（P0-1），预热线程与请求线程冷启动
    并发加载同一本书时只会构建一次，不会出现双加载互踩卡死。
    """
    import time as _t
    from config import ContentType
    from core.indexer import list_books
    from core.retriever import get_retriever

    with _WARMUP_STATE_LOCK:
        _WARMUP_STATE["started_at"] = _t.strftime("%Y-%m-%d %H:%M:%S")
        preloaded = _WARMUP_STATE["preloaded"]
    try:
        # 预加载规则书/模组检索器
        for ct in (ContentType.RULEBOOK, ContentType.MODULE):
            for name in list_books(DEFAULT_CONFIG, ct):
                try:
                    get_retriever(DEFAULT_CONFIG, name, ct)
                    with _WARMUP_STATE_LOCK:
                        preloaded.append((ct, name))
                except Exception as e:
                    _log_warmup(f"预加载 {ct}/{name} 失败: {e}")
        # 预热 embedding：触发一次在线调用，建立连接复用
        rule_books = list(list_books(DEFAULT_CONFIG, ContentType.RULEBOOK))
        if rule_books:
            try:
                retriever = get_retriever(DEFAULT_CONFIG, rule_books[0],
                                          ContentType.RULEBOOK)
                retriever.embeddings.embed_query("预热")
            except Exception as e:
                _log_warmup(f"embedding 预热失败: {e}")
        with _WARMUP_STATE_LOCK:
            _WARMUP_STATE["status"] = "done"
        _log_warmup(f"索引/embedding 预热完成（已预加载 {len(preloaded)} 本）")
    except Exception as e:
        with _WARMUP_STATE_LOCK:
            _WARMUP_STATE["status"] = "failed"
            _WARMUP_STATE["error"] = str(e)
        _log_warmup(f"预热异常: {e}")
    finally:
        with _WARMUP_STATE_LOCK:
            _WARMUP_STATE["finished_at"] = _t.strftime("%Y-%m-%d %H:%M:%S")


_threading.Thread(target=_warmup_indexes, daemon=True).start()


# ---- 管理工具 ----
@mcp.tool()
def rule_list_indexes() -> str:
    """列出所有已建索引的规则书，返回书名和 chunk 数。"""
    return json.dumps({"books": _manager.list_indexes()}, ensure_ascii=False)


@mcp.tool()
def rule_warmup_status() -> str:
    """查询服务启动预热状态（P3-1 就绪信号）。参数: 无。
    返回: status=running/done/failed, preloaded=已预加载的书籍列表,
    started_at/finished_at=起止时间, error=预热错误信息(若有)。
    客户端应等待 status=done 后再发首次 rule_retrieve，可替代盲等固定时长。"""
    with _WARMUP_STATE_LOCK:
        state = dict(_WARMUP_STATE)
        state["preloaded"] = list(_WARMUP_STATE["preloaded"])
    return json.dumps(state, ensure_ascii=False)


@mcp.tool()
def rule_build_index(file_path: str, book_name: str) -> str:
    """上传规则书构建索引，返回 task_id。参数: file_path=PDF路径, book_name=规则书名。"""
    if not resolve_project_path(file_path).exists():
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
def rule_retrieve(query: str, book: str = "", top_k: int = 5, mode: str = "rule",
                  context_k: int = 0) -> str:
    """在规则书中混合检索规则。参数: query=查询文本, book=规则书名(可选),
    top_k=返回条数, mode=rule/judge/quote/narrative,
    context_k=相邻扩展数(>0时对每个命中块追加同章节相邻上下文,避免规则被拆分)。
    返回含出处(章节/页码)的规则片段。这是 GM 主持和规则问答的核心工具。"""
    if not query:
        return json.dumps({"error": "query 不能为空"})
    try:
        results = _service.retrieve_dicts(
            query, book_name=book or None, top_k=top_k, mode=mode,
            context_k=context_k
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


# ===========================================================================
# 模组 RAG 工具（分阶段防剧透检索 + GM 标注）
# ===========================================================================

@mcp.tool()
def module_list_indexes() -> str:
    """列出所有已建索引的模组，返回模组名和 chunk 数。"""
    return json.dumps({"modules": _module_service.list_indexes()}, ensure_ascii=False)


@mcp.tool()
def module_build_index(file_path: str, book_name: str,
                       annotation_path: str = "") -> str:
    """构建模组索引（同步）。参数: file_path=模组PDF路径, book_name=模组名,
    annotation_path=可选GM标注文件路径。"""
    result = _module_service.build_index(
        file_path, book_name, annotation_path or None)
    return json.dumps(result, ensure_ascii=False)


@mcp.tool()
def module_delete_index(book_name: str) -> str:
    """删除某模组的索引。参数: book_name。"""
    ok = _module_service.delete_index(book_name)
    return json.dumps({"deleted": ok})


@mcp.tool()
def module_structure(book_name: str) -> str:
    """获取模组的场景树与剧情阶段（供 GM 了解剧情推进结构）。参数: book_name。"""
    st = _module_service.get_structure(book_name)
    if not st:
        return json.dumps({"error": "未找到该模组索引"})
    return json.dumps(st, ensure_ascii=False)


@mcp.tool()
def module_retrieve(query: str, book: str, stage: str = "", top_k: int = 5,
                    scene_id: str = "", audience: str = "all",
                    met_conditions: str = "",
                    preferred_scene_id: str = "", context_k: int = 0) -> str:
    """在模组中分阶段检索（防剧透）。参数: query=查询, book=模组名,
    stage=玩家当前剧情阶段(如 地点2/第一场), top_k=返回条数(场景很长可调大),
    scene_id=当前场景(用于过滤), audience=视角(all/主持人),
    met_conditions=已满足条件(逗号分隔),
    preferred_scene_id=偏好场景(该场景结果优先返回并按剧情顺序排列,减少跨场景污染),
    context_k=相邻扩展数(>0时对每个命中块追加同场景相邻sequence的上下文块,
    避免分块过细/单块信息不足导致的剧情割裂)。
    若指定 stage，未解锁阶段的块会被物理过滤（不剧透）；不指定则为 GM 全量。"""
    if not query:
        return json.dumps({"error": "query 不能为空"})
    try:
        conds = [c.strip() for c in met_conditions.split(",")] if met_conditions else None
        return json.dumps(_module_service.retrieve(
            query, book, top_k=top_k, stage=stage or None,
            scene_id=scene_id or None, audience=audience,
            met_conditions=conds,
            preferred_scene_id=preferred_scene_id or None,
            context_k=context_k), ensure_ascii=False)
    except Exception as e:
        return json.dumps({"error": str(e)})


@mcp.tool()
def module_retrieve_gm(query: str, book: str, top_k: int = 5) -> str:
    """GM 全量检索（主持人全知，含未来剧情，供准备/前瞻调整）。参数: query, book, top_k。"""
    if not query:
        return json.dumps({"error": "query 不能为空"})
    try:
        return json.dumps(_module_service.retrieve_gm(query, book, top_k),
                          ensure_ascii=False)
    except Exception as e:
        return json.dumps({"error": str(e)})


@mcp.tool()
def module_list_chunks(book: str, scene_id: str = "") -> str:
    """列出模组的待标注 chunk（含当前视角/条件/文本），供 GM 准备阶段审阅。
    参数: book=模组名, scene_id=可选场景过滤。"""
    res = _module_service.list_chunks(book, scene_id=scene_id or None)
    return json.dumps(res, ensure_ascii=False)


@mcp.tool()
def module_decide_chunk(book_name: str, chunk_id: str,
                        expose_to_player: bool = True, audience: str = "",
                        conditions_json: str = "") -> str:
    """GM 决策某 chunk 是否可暴露给玩家。参数: book_name, chunk_id,
    expose_to_player=是否可暴露给玩家(true=all/false=主持人专用),
    audience=手动指定视角, conditions_json=可选解锁条件JSON数组
    ([{"desc":"侦查成功","type":"check","skill":"侦查"}]...)。"""
    import json as _json
    conditions = []
    if conditions_json:
        try:
            conditions = _json.loads(conditions_json)
        except Exception:
            return json.dumps({"error": "conditions_json 不是合法 JSON"})
    res = _module_service.decide_chunk(
        book_name, chunk_id, expose_to_player=expose_to_player,
        audience=audience or None, conditions=conditions or None)
    return json.dumps(res, ensure_ascii=False)


@mcp.tool()
def module_adopt_auto_conditions(book_name: str, chunk_id: str) -> str:
    """把某 chunk 的自动抽取条件采纳为正式生效条件（让条件披露机制跑通）。
    参数: book_name=模组名, chunk_id=目标chunk id(可带_L1后缀)。
    采纳后该条件参与防剧透过滤，并落盘标注文件。"""
    res = _module_service.adopt_auto_conditions(book_name, chunk_id)
    return json.dumps(res, ensure_ascii=False)


@mcp.tool()
def module_apply_annotations(book_name: str, annotation_path: str = "") -> str:
    """把 GM 标注直接更新到已构建的模组索引（就地修改 chunks.json 的 meta，
    不重新向量化，即时生效）。参数: book_name=模组名,
    annotation_path=可选标注文件路径(留空则用 decide_chunk 默认落盘位置
    data/_annotations/{book_name}.json)。
    用于「构建 → 标注 → 更新」流程的最后一步，替代需要重新 embedding 的重建。"""
    res = _module_service.apply_annotations(
        book_name, annotation_path or None)
    return json.dumps(res, ensure_ascii=False)


if __name__ == "__main__":
    mcp.run(transport="stdio")
