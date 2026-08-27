# -*- coding: utf-8 -*-
"""重建 RAG：清空旧索引，按统一存储约定重新生成全部索引。

统一存储约定（与 _books.json 中 source_pdf 一致）：
  规则书 → data/rulebooks/<文件名>.pdf         （书名 = 文件名去 .pdf）
  模组   → data/modules/<书名>/<文件名>.pdf    （书名 = 模组文件夹名）

用法：
  python script/rebuild_rag.py
"""
import shutil
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv
load_dotenv()

from config import DEFAULT_CONFIG, ContentType
from core.indexer import list_books
from service.index_manager import IndexManager
from service.module_service import ModuleService


def main():
    # 1. 清空旧索引（旧 _books.json 一并清掉）
    for ct in (ContentType.RULEBOOK, ContentType.MODULE):
        sub = DEFAULT_CONFIG.index_subdir(ct)
        if sub.exists():
            for child in sub.iterdir():
                if child.is_dir():
                    shutil.rmtree(child)
                else:
                    child.unlink(missing_ok=True)
        print(f"[clean] 已清空索引目录: {sub}")

    # 2. 规则书
    rule_dir = DEFAULT_CONFIG.data_subdir(ContentType.RULEBOOK)
    rule_dir.mkdir(parents=True, exist_ok=True)
    mgr = IndexManager(DEFAULT_CONFIG, content_type=ContentType.RULEBOOK)
    rule_pdfs = sorted(rule_dir.glob("*.pdf"))
    print(f"\n[rulebook] 共 {len(rule_pdfs)} 本规则书")
    for pdf in rule_pdfs:
        name = pdf.stem
        print(f"[rulebook] 构建 {name} <- {pdf.name} ...")
        res = mgr.build_index_sync(str(pdf), name)
        if res["status"] == "done":
            r = res["result"]
            print(f"  done: {r['chunks']} chunks / {r['total_vectors']} 向量")
        else:
            print(f"  FAILED: {res['error']}")

    # 3. 模组
    mod_dir = DEFAULT_CONFIG.data_subdir(ContentType.MODULE)
    mod_dir.mkdir(parents=True, exist_ok=True)
    svc = ModuleService(DEFAULT_CONFIG)
    mod_dirs = [d for d in sorted(mod_dir.iterdir()) if d.is_dir()]
    print(f"\n[module] 共 {len(mod_dirs)} 个模组")
    for book_dir in mod_dirs:
        pdfs = list(book_dir.glob("*.pdf"))
        if not pdfs:
            print(f"[module] 跳过 {book_dir.name}（目录内无 PDF）")
            continue
        pdf = pdfs[0]
        name = book_dir.name
        print(f"[module] 构建 {name} <- {pdf.name} ...")
        res = svc.build_index(str(pdf), name)
        if res["status"] == "done":
            r = res["result"]
            print(f"  done: {r['chunks']} chunks / {r['total_vectors']} 向量"
                  f"（annotation: {r.get('annotation', {}).get('applied', 0)} 条应用）")
        else:
            print(f"  FAILED: {res['error']}")

    # 4. 汇总：打印重建后 _books.json 的 source_pdf（应与实际存储一致）
    print("\n[summary] 重建后的 _books.json 注册表：")
    for ct, label in [(ContentType.RULEBOOK, "rulebooks"),
                      (ContentType.MODULE, "modules")]:
        print(f"\n  == {label} ==")
        for name, info in list_books(DEFAULT_CONFIG, ct).items():
            print(f"  {name}: dir={info['dir']} source_pdf={info.get('source_pdf')}")


if __name__ == "__main__":
    main()
