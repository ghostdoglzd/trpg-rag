# -*- coding: utf-8 -*-
"""HTTP REST API：给前端/跨语言客户端调用。

启动: python -m interfaces.api  (默认 127.0.0.1:8000)

端点:
  GET  /indexes            列出索引
  GET  /indexes/{book}     索引信息
  POST /indexes/build      构建索引 {file_path, book_name}
  GET  /indexes/tasks/{id} 查询构建进度
  DELETE /indexes/{book}   删除索引
  GET  /retrieve           检索 ?query=&book=&top_k=&mode=
"""
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from dotenv import load_dotenv
load_dotenv()

from typing import Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from config import DEFAULT_CONFIG, resolve_project_path
from service.index_manager import IndexManager
from service.module_service import ModuleService
from service.retrieve_service import RetrieveService

app = FastAPI(title="TRPG RAG API", version="1.0.0")

# CORS（允许前端跨域调用）
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# 全局服务实例
_manager = IndexManager(DEFAULT_CONFIG)
_service = RetrieveService(DEFAULT_CONFIG)
_module_service = ModuleService(DEFAULT_CONFIG)


# ---- 请求/响应模型 ----
class BuildRequest(BaseModel):
    file_path: str
    book_name: str


class ModuleBuildRequest(BaseModel):
    file_path: str
    book_name: str
    annotation_path: Optional[str] = None


class DecideRequest(BaseModel):
    book_name: str
    chunk_id: str
    expose_to_player: Optional[bool] = None
    audience: Optional[str] = None
    conditions: Optional[list] = None
    note: Optional[str] = None


class ApplyAnnotationsRequest(BaseModel):
    book_name: str
    annotation_path: Optional[str] = None


# ---- 管理接口 ----
@app.get("/indexes")
def list_indexes():
    return {"books": _manager.list_indexes()}


@app.get("/indexes/{book_name}")
def book_info(book_name: str):
    info = _manager.get_book_info(book_name)
    if not info:
        raise HTTPException(404, f"未找到索引: {book_name}")
    return info


@app.post("/indexes/build")
def build_index(req: BuildRequest):
    if not resolve_project_path(req.file_path).exists():
        raise HTTPException(400, f"文件不存在: {req.file_path}")
    task_id = _manager.build_index(req.file_path, req.book_name)
    return {"task_id": task_id, "status": "pending"}


@app.get("/indexes/tasks/{task_id}")
def build_status(task_id: str):
    status = _manager.build_status(task_id)
    if not status:
        raise HTTPException(404, f"任务不存在: {task_id}")
    return status


@app.delete("/indexes/{book_name}")
def delete_index(book_name: str):
    ok = _manager.delete_index(book_name)
    if not ok:
        raise HTTPException(404, f"未找到索引: {book_name}")
    return {"deleted": book_name}


# ---- 检索接口 ----
@app.get("/retrieve")
def retrieve(
    query: str,
    book: Optional[str] = None,
    top_k: int = 5,
    mode: str = "rule",
):
    if not query:
        raise HTTPException(400, "query 不能为空")
    try:
        results = _service.retrieve_dicts(query, book_name=book, top_k=top_k, mode=mode)
        return {"query": query, "book": book, "results": results}
    except ValueError as e:
        raise HTTPException(400, str(e))


@app.get("/health")
def health():
    return {"status": "ok", "books": _service.list_books(),
            "modules": [b["name"] for b in _module_service.list_indexes()]}


# ===========================================================================
# 模组 RAG 端点（分阶段防剧透检索 + GM 标注）
# ===========================================================================

# ---- 管理 ----
@app.get("/modules/indexes")
def module_list_indexes():
    return {"modules": _module_service.list_indexes()}


@app.get("/modules/indexes/{book_name}")
def module_book_info(book_name: str):
    info = _module_service.get_book_info(book_name)
    if not info:
        raise HTTPException(404, f"未找到模组索引: {book_name}")
    return info


@app.get("/modules/indexes/{book_name}/structure")
def module_structure(book_name: str):
    """获取模组场景树与剧情阶段（供前端展示进度推进）。"""
    st = _module_service.get_structure(book_name)
    if not st:
        raise HTTPException(404, f"未找到模组索引: {book_name}")
    return st


@app.post("/modules/indexes/build")
def module_build_index(req: ModuleBuildRequest):
    """构建模组索引（同步）。可选 annotation_path 应用 GM 标注。"""
    result = _module_service.build_index(
        req.file_path, req.book_name, req.annotation_path)
    if result["status"] == "failed":
        raise HTTPException(400, result.get("error", "构建失败"))
    return result


@app.delete("/modules/indexes/{book_name}")
def module_delete_index(book_name: str):
    ok = _module_service.delete_index(book_name)
    if not ok:
        raise HTTPException(404, f"未找到模组索引: {book_name}")
    return {"deleted": book_name}


# ---- 检索（分阶段防剧透）----
@app.get("/modules/retrieve")
def module_retrieve(
    query: str,
    book: str,
    top_k: int = 5,
    stage: Optional[str] = None,
    scene_id: Optional[str] = None,
    audience: str = "all",
    met_conditions: Optional[str] = None,
    stage_order: Optional[str] = None,
    preferred_scene_id: Optional[str] = None,
    context_k: int = 0,
):
    """模组分阶段检索（防剧透）。

    stage 传入表示「玩家当前只推进到该阶段」，未解锁阶段被物理过滤。
    不传 stage → GM 全量检索（主持人全知）。stage_order 用逗号分隔。
    preferred_scene_id：偏好场景，该场景结果优先返回并按剧情顺序排列。
    context_k：相邻扩展数，>0 时追加同场景相邻 sequence 的上下文块。
    """
    if not query:
        raise HTTPException(400, "query 不能为空")
    conds = [c.strip() for c in met_conditions.split(",")] if met_conditions else None
    sorder = [s.strip() for s in stage_order.split(",")] if stage_order else None
    try:
        return _module_service.retrieve(
            query, book, top_k=top_k, stage=stage, stage_order=sorder,
            scene_id=scene_id, audience=audience, met_conditions=conds,
            preferred_scene_id=preferred_scene_id, context_k=context_k)
    except ValueError as e:
        raise HTTPException(400, str(e))


@app.get("/modules/retrieve_gm")
def module_retrieve_gm(query: str, book: str, top_k: int = 5):
    """GM 全量检索（主持人全知，含未来剧情，供准备/前瞻调整）。"""
    if not query:
        raise HTTPException(400, "query 不能为空")
    return _module_service.retrieve_gm(query, book, top_k)


# ---- 标注（GM 准备阶段决定曝光范围/条件）----
@app.get("/modules/annotate/chunks")
def module_list_chunks(book: str, scene_id: Optional[str] = None):
    """列出某模组的待标注 chunk（暴露视角/条件/文本供 GM 审阅）。"""
    res = _module_service.list_chunks(book, scene_id=scene_id)
    if "error" in res:
        raise HTTPException(404, res["error"])
    return res


@app.post("/modules/annotate/decide")
def module_decide_chunk(req: DecideRequest):
    """GM 决策：决定某 chunk 是否可暴露给玩家 + 解锁条件。"""
    res = _module_service.decide_chunk(
        req.book_name, req.chunk_id,
        expose_to_player=req.expose_to_player,
        audience=req.audience, conditions=req.conditions, note=req.note)
    if "error" in res:
        raise HTTPException(400, res["error"])
    return res


@app.post("/modules/annotate/adopt")
def module_adopt_auto_conditions(book: str, chunk_id: str):
    """把某 chunk 的自动抽取条件采纳为正式生效条件（3.1 修复）。"""
    res = _module_service.adopt_auto_conditions(book, chunk_id)
    if "error" in res:
        raise HTTPException(400, res["error"])
    return res


@app.post("/modules/annotate/apply")
def module_apply_annotations(req: ApplyAnnotationsRequest):
    """把 GM 标注就地更新到已构建索引（改 chunks.json 的 meta，不重新向量化）。
    annotation_path 留空则用 decide_chunk 的默认落盘位置。"""
    res = _module_service.apply_annotations(
        req.book_name, req.annotation_path)
    if res["status"] == "failed":
        raise HTTPException(400, res.get("error", "更新失败"))
    return res


@app.get("/modules/annotate/{book_name}")
def module_get_annotation(book_name: str):
    """导出某模组的标注进度。"""
    res = _module_service.get_annotation(book_name)
    if "error" in res:
        raise HTTPException(404, res["error"])
    return res


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)
