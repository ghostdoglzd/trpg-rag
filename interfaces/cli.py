# -*- coding: utf-8 -*-
"""命令行接口（CLI）：管理规则书索引 + 检索。

用法:
    python -m interfaces.cli list                        # 列出索引
    python -m interfaces.cli build <pdf> --book 书名      # 构建索引(同步)
    python -m interfaces.cli delete --book 书名           # 删除索引
    python -m interfaces.cli info --book 书名             # 索引信息
    python -m interfaces.cli retrieve "查询" --book 书名   # 检索
    python -m interfaces.cli tasks                        # 查看后台任务
"""
import sys
import argparse
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from dotenv import load_dotenv
load_dotenv()

from config import DEFAULT_CONFIG
from service.index_manager import IndexManager
from service.retrieve_service import RetrieveService


def cmd_list(args):
    mgr = IndexManager(DEFAULT_CONFIG)
    books = mgr.list_indexes()
    if not books:
        print("暂无已建索引的规则书")
        return
    print(f"{'书名':<20} {'chunks':<8} {'父文档':<8} 目录")
    for b in books:
        print(f"{b['name']:<20} {b['chunks']:<8} {b['parents']:<8} {b['dir']}")


def cmd_build(args):
    mgr = IndexManager(DEFAULT_CONFIG)
    print(f"构建索引: {args.book} <- {args.pdf} ...")
    result = mgr.build_index_sync(str(args.pdf), args.book)
    if result["status"] == "done":
        r = result["result"]
        print(f"  完成! {r['chunks']} chunks, {r['parents']} 父文档, "
              f"{r['total_vectors']} 向量")
    else:
        print(f"  失败: {result['error']}")


def cmd_delete(args):
    mgr = IndexManager(DEFAULT_CONFIG)
    ok = mgr.delete_index(args.book)
    print(f"删除 {args.book}: {'成功' if ok else '未找到'}")


def cmd_info(args):
    mgr = IndexManager(DEFAULT_CONFIG)
    info = mgr.get_book_info(args.book)
    if not info:
        print(f"未找到索引: {args.book}")
        return
    for k, v in info.items():
        print(f"  {k}: {v}")


def cmd_retrieve(args):
    svc = RetrieveService(DEFAULT_CONFIG)
    results = svc.retrieve_dicts(args.query, book_name=args.book, top_k=args.topk)
    if not results:
        print("无结果")
        return
    for i, r in enumerate(results, 1):
        ctx = f"{r['chapter']}" + (f" > {r['section']}" if r["section"] else "")
        print(f"{i}. [{r['score']:.3f}] {ctx} (第{r['page']}页)")
        print(f"   {r['text'][:80]}...")


def cmd_tasks(args):
    mgr = IndexManager(DEFAULT_CONFIG)
    tasks = mgr.list_tasks()
    if not tasks:
        print("无后台任务")
        return
    for t in tasks:
        print(f"  {t['task_id']} | {t['book_name']} | {t['status']} | {t['progress']*100:.0f}%")


def main():
    parser = argparse.ArgumentParser(prog="rule-reader", description="TRPG 规则书 RAG 工具")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_list = sub.add_parser("list", help="列出索引")
    p_list.set_defaults(func=cmd_list)

    p_build = sub.add_parser("build", help="构建索引")
    p_build.add_argument("pdf", help="PDF 路径")
    p_build.add_argument("--book", required=True, help="规则书名")
    p_build.set_defaults(func=cmd_build)

    p_delete = sub.add_parser("delete", help="删除索引")
    p_delete.add_argument("--book", required=True)
    p_delete.set_defaults(func=cmd_delete)

    p_info = sub.add_parser("info", help="索引信息")
    p_info.add_argument("--book", required=True)
    p_info.set_defaults(func=cmd_info)

    p_ret = sub.add_parser("retrieve", help="检索")
    p_ret.add_argument("query")
    p_ret.add_argument("--book", required=True)
    p_ret.add_argument("--topk", type=int, default=5)
    p_ret.set_defaults(func=cmd_retrieve)

    p_tasks = sub.add_parser("tasks", help="查看后台任务")
    p_tasks.set_defaults(func=cmd_tasks)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
