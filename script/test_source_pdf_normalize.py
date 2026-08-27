# -*- coding: utf-8 -*-
"""source_pdf 规范化测试：验证生成 _books.json 时 source_pdf 与实际存储地址一致。

背景 Bug：_books.json 里记录的 source_pdf 曾出现三种混杂格式（相对/绝对正斜杠/
绝对反斜杠），且部分指向实际不存在的文件（如"侠界之旅"），导致删除索引时
删不到原文、标注器无法重解析源 PDF。

修复约定（唯一存储格式）：
  规则书 → data/rulebooks/<原文件名>.pdf
  模组   → data/modules/<书名>/<原文件名>.pdf
  source_pdf 一律记录「相对项目根 + 正斜杠」的相对路径。

用法：
  python script/test_source_pdf_normalize.py   # 只跑离线测试（不调 embedding API）
"""
import os
import shutil
import sys
import tempfile
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from config import DEFAULT_CONFIG, ContentType, resolve_project_path, to_project_rel_str  # noqa: E402
from core.indexer import normalize_source_pdf  # noqa: E402
from core.indexer import list_books  # noqa: E402


class Tester:
    def __init__(self):
        self.passed = 0
        self.failed = 0
        self.results = []

    def check(self, name, condition, detail=""):
        ok = bool(condition)
        if ok:
            self.passed += 1
        else:
            self.failed += 1
        self.results.append((name, ok, detail))

    def section(self, title):
        print(f"\n{'=' * 70}\n{title}\n{'=' * 70}")

    def report(self) -> int:
        print(f"\n{'=' * 70}\n测试完成: PASS {self.passed} / FAIL {self.failed}")
        for name, ok, detail in self.results:
            mark = "PASS" if ok else "FAIL"
            extra = f"  [{detail}]" if detail and not ok else ""
            print(f"  [{mark}] {name}{extra}")
        return 0 if self.failed == 0 else 1


t = Tester()
tmp = Path(tempfile.mkdtemp(prefix="srcpdf_test_"))

rb_dir = DEFAULT_CONFIG.data_subdir(ContentType.RULEBOOK)
mod_dir = DEFAULT_CONFIG.data_subdir(ContentType.MODULE)
rb_dir.mkdir(parents=True, exist_ok=True)

# 清理辅助：删除测试产生的临时 fake 文件/目录
_test_artifacts = [
    rb_dir / "_tmp_相对.pdf",
    rb_dir / "外来.pdf",
    mod_dir / "测试模组",
    mod_dir / "外部模组",
]


def cleanup():
    for p in _test_artifacts:
        if p.exists():
            if p.is_dir():
                shutil.rmtree(p, ignore_errors=True)
            else:
                p.unlink(missing_ok=True)


try:
    # ---- T1: 源文件已在 data/rulebooks/ 下（相对路径）----
    t.section("T1 已在约定位置（data/rulebooks/ 相对路径）")
    f1 = rb_dir / "_tmp_相对.pdf"
    f1.write_bytes(b"%PDF-1.4 fake")
    norm1 = normalize_source_pdf(DEFAULT_CONFIG, ContentType.RULEBOOK, "测试书A", str(f1))
    t.check("返回规范相对路径", norm1 == "data/rulebooks/_tmp_相对.pdf", norm1)
    t.check("文件未被移动", f1.exists())

    # ---- T2/T3: 绝对正斜杠 / 绝对反斜杠路径 -> 同一规范结果 ----
    t.section("T2/T3 绝对路径（正斜杠/反斜杠）统一规范化")

    # ---- T4: 不在 data/ 下的文件 -> 归档到 data/rulebooks/ ----
    t.section("T4 外来文件归档到 data/rulebooks/")
    f2 = tmp / "外来.pdf"
    f2.write_bytes(b"%PDF-1.4 fake")
    norm4 = normalize_source_pdf(DEFAULT_CONFIG, ContentType.RULEBOOK, "外来书", str(f2))
    t.check("归档位置正确", norm4 == "data/rulebooks/外来.pdf", norm4)
    t.check("归档后文件存在", (rb_dir / "外来.pdf").exists())
    t.check("源文件已移动（临时目录不再保留）", not f2.exists())

    # ---- T5: CWD 无关性（基于 PROJECT_ROOT 而非当前目录）----
    t.section("T5 与当前工作目录解耦")
    old_cwd = Path.cwd()
    try:
        os.chdir(tmp)
        norm5 = normalize_source_pdf(
            DEFAULT_CONFIG, ContentType.RULEBOOK, "测试书A",
            "data/rulebooks/_tmp_相对.pdf")
        t.check("CWD 变化后仍解析正确", norm5 == "data/rulebooks/_tmp_相对.pdf",
                f"cwd={Path.cwd()}, norm={norm5}")
    finally:
        os.chdir(old_cwd)

    # ---- T6: 模组已在 data/modules/<书名>/ 下 ----
    t.section("T6 模组已在约定位置（data/modules/<书名>/）")
    f3 = mod_dir / "测试模组" / "模组.pdf"
    f3.parent.mkdir(parents=True, exist_ok=True)
    f3.write_bytes(b"%PDF-1.4 fake")
    norm6 = normalize_source_pdf(DEFAULT_CONFIG, ContentType.MODULE, "测试模组", str(f3))
    t.check("返回规范相对路径", norm6 == "data/modules/测试模组/模组.pdf", norm6)

    # ---- T7: 模组外来文件 -> 归档到 data/modules/<书名>/ ----
    t.section("T7 模组外来文件归档")
    f4 = tmp / "外部模组.pdf"
    f4.write_bytes(b"%PDF-1.4 fake")
    norm7 = normalize_source_pdf(DEFAULT_CONFIG, ContentType.MODULE, "外部模组", str(f4))
    t.check("归档位置正确", norm7 == "data/modules/外部模组/外部模组.pdf", norm7)
    t.check("归档后文件存在",
            (mod_dir / "外部模组" / "外部模组.pdf").exists())

    norm2 = normalize_source_pdf(
        DEFAULT_CONFIG, ContentType.RULEBOOK, "测试书A", str(f1).replace("\\", "/"))
    t.check("绝对正斜杠 → 规范相对", norm2 == "data/rulebooks/_tmp_相对.pdf", norm2)
    norm3 = normalize_source_pdf(
        DEFAULT_CONFIG, ContentType.RULEBOOK, "测试书A", str(f1))
    t.check("绝对反斜杠 → 规范相对", norm3 == "data/rulebooks/_tmp_相对.pdf", norm3)


    # ---- T8: 空 / 不存在路径 ----
    t.section("T8 空/不存在路径")
    t.check("空路径返回空", normalize_source_pdf(DEFAULT_CONFIG, ContentType.RULEBOOK, "x", "") == "")
    t.check("不存在路径返回空",
            normalize_source_pdf(DEFAULT_CONFIG, ContentType.RULEBOOK, "x",
                                 str(tmp / "不存在.pdf")) == "")

    # ---- T9: 存量 _books.json 一致性检查（重建 rag 后应全部通过）----
    t.section("T9 存量 _books.json 中 source_pdf 与实存位置一致性")
    for ct, label in [(ContentType.RULEBOOK, "rulebooks"),
                      (ContentType.MODULE, "modules")]:
        for name, info in list_books(DEFAULT_CONFIG, ct).items():
            sp = info.get("source_pdf", "")
            if not sp:
                t.check(f"{label}/{name} 无 source_pdf 记录", True)
                continue
            p = resolve_project_path(sp)
            t.check(f"{label}/{name} source_pdf 可解析到真实文件", p.exists(),
                    f"记录={sp} -> 解析={p}")
            norm = to_project_rel_str(p)
            t.check(f"{label}/{name} source_pdf 格式统一", norm == sp.replace("\\", "/"),
                    f"记录={sp} 规范={norm}")

    # ---- T10: 构建入口归一化（_save_book_meta 写入值 = 规范化值）----
    t.section("T10 构建入口归一化（仅验证写入值，不调 embedding API）")
    from core.chunker import Chunk, ChunkResult
    cr = ChunkResult(
        chunks=[Chunk(id="c1", text="测试", page=1)],
        parents=[],
    )
    builder = __import__("core.indexer", fromlist=["IndexBuilder"]).IndexBuilder(
        DEFAULT_CONFIG, content_type=ContentType.RULEBOOK)
    source_pdf = normalize_source_pdf(DEFAULT_CONFIG, ContentType.RULEBOOK,
                                      "测试书A", str(f1))
    builder._save_book_meta("测试书A", cr, source_pdf=source_pdf)
    meta = list_books(DEFAULT_CONFIG, ContentType.RULEBOOK).get("测试书A", {})
    t.check("_books.json 写入 source_pdf 为规范相对路径",
            meta.get("source_pdf") == "data/rulebooks/_tmp_相对.pdf",
            f"写入={meta.get('source_pdf')}")
    # 清理测试写入的注册表条目
    import json
    meta_path = DEFAULT_CONFIG.index_subdir(ContentType.RULEBOOK) / "_books.json"
    if meta_path.exists():
        books = json.loads(meta_path.read_text(encoding="utf-8"))
        books.pop("测试书A", None)
        meta_path.write_text(json.dumps(books, ensure_ascii=False, indent=2),
                             encoding="utf-8")
finally:
    cleanup()
    shutil.rmtree(tmp, ignore_errors=True)

sys.exit(t.report())
