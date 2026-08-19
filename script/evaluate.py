# -*- coding: utf-8 -*-
"""检索评测脚本：基于 benchmarks 测试数据，评测规则书向量库的检索效果。

复用 core/evaluate 的评测工具（load_test_set / evaluate_retriever / print_summary）。

使用说明：
  1. 确保 data/rulebooks/ 下有规则书 PDF，且已构建向量库（见下方 build）。
  2. 修改下方 PDF 路径和书名以适配你的规则书。
  3. 修改 benchmarks/test_set.json 的查询和 expected。

用法：
  python script/evaluate.py          # 若向量库已存在，只评测检索
  python script/evaluate.py build    # 先构建向量库，再评测
"""
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv
load_dotenv()

from config import DEFAULT_CONFIG, ContentType
from core.evaluate import load_test_set, evaluate_retriever, print_summary
from core.indexer import to_safe_dir_name

# ---------------------------------------------------------------------------
# 可修改的配置（适配你自己的规则书）
# ---------------------------------------------------------------------------
PDF_PATH = "data/rulebooks/明日方舟TRPG规则书v0.36.pdf"
BOOK_NAME = "明日方舟TRPG"
TEST_SET = "benchmarks/test_set.json"
TOP_K = 5
# 内容类型：规则书用 rulebook，模组用 module（模组模块上线后使用）
CONTENT_TYPE = ContentType.RULEBOOK
# ---------------------------------------------------------------------------


def build_index():
    """构建向量库（解析 -> 分块 -> 索引）。"""
    from service.index_manager import IndexManager
    mgr = IndexManager(DEFAULT_CONFIG, content_type=CONTENT_TYPE)
    result = mgr.build_index_sync(PDF_PATH, BOOK_NAME)
    if result["status"] == "done":
        r = result["result"]
        print(f"构建完成: {r['chunks']} chunks, {r['parents']} 父文档, "
              f"{r['total_vectors']} 向量")
    else:
        raise RuntimeError(f"构建失败: {result['error']}")


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "build":
        build_index()

    # 确认向量库存在
    book_dir = DEFAULT_CONFIG.book_index_dir(
        CONTENT_TYPE, to_safe_dir_name(BOOK_NAME))
    if not (book_dir / "faiss.index").exists():
        print("未找到向量库，先构建（或运行 python script/evaluate.py build）...")
        build_index()

    # 用 core/evaluate 评测
    from core.retriever import get_retriever
    retriever = get_retriever(DEFAULT_CONFIG, BOOK_NAME, CONTENT_TYPE)
    test_set = load_test_set(TEST_SET)

    print(f"评测规则书: {BOOK_NAME} | 测试集: {len(test_set)} 条 | top{TOP_K}")

    def retrieve_fn(query, kwargs):
        return retriever.retrieve(query, top_k=kwargs.get("top_k", TOP_K))

    summary = evaluate_retriever(retrieve_fn, test_set, top_k=TOP_K)
    print_summary(summary)


if __name__ == "__main__":
    main()
