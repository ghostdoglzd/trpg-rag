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

from config import DEFAULT_CONFIG
from service.index_manager import IndexManager
from service.retrieve_service import RetrieveService

app = FastAPI(title="TRPG 规则书 RAG API", version="1.0.0")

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


# ---- 请求/响应模型 ----
class BuildRequest(BaseModel):
    file_path: str
    book_name: str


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
    if not Path(req.file_path).exists():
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
    return {"status": "ok", "books": _service.list_books()}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)
