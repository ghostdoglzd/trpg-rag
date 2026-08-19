# -*- coding: utf-8 -*-
"""模组分块结果查阅工具。

方便检查模组 RAG 的分块是否符预期：查看场景树、每个场景下的信息块、
块的元数据（stage/audience/block_type/conditions 等），并支持过滤与全文搜索。

数据源两种：
  - real （默认）: 读取已建索引的 faiss_index/modules/<book>/chunks.json，
                  这是真实入库、参与检索的数据，最贴近线上表现。
  - parse        : 实时解析模组 PDF 后分块，便于在入库前检查。

用法：
  python script/inspect_module.py                     # 交互模式（real 源）
  python script/inspect_module.py parse               # 用实时解析源进入交互模式
  python script/inspect_module.py --mode real list    # 单次命令模式

交互命令：
  list / 回车         场景树概览
  scene <id>          查看某场景的块（如 scene S-03）
  all                 查看全部块（可配合过滤）
  stage <stage>       按剧情阶段过滤（如 stage 地点2）
  type <block_type>   按块类型过滤（narrative/dialogue/gm_guide/...）
  audience <aud>      按视角过滤（all/主持人/玩家）
  grep <关键词>        全文搜索
  cond                只看带条件（多级披露）的块
  plain               只看无条件（普通可见）的块
  source real|parse   切换数据源
  quit                退出
"""
import json
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv
load_dotenv()

from config import DEFAULT_CONFIG, ContentType
from core.indexer import to_safe_dir_name

# ---------------------------------------------------------------------------
# 可修改的配置（对齐 test_module_rag.py）
# ---------------------------------------------------------------------------
PDF_PATH = "data/modules/黑水溪/[COC模组翻译]黑水溪-Blackwater Creek.pdf"
BOOK_NAME = "黑水溪"
CONTENT_TYPE = ContentType.MODULE

# 块类型 → 中文标签（便于阅读）
TYPE_LABELS = {
    "narrative": "叙事", "dialogue": "对白", "gm_guide": "主持人引导",
    "setting": "设定", "action_note": "动作注记", "handout": "材料",
}


# ---------------------------------------------------------------------------
# 数据加载
# ---------------------------------------------------------------------------
def load_from_index() -> list:
    """从已建索引的 chunks.json 加载（真实入库数据）。"""
    index_dir = DEFAULT_CONFIG.book_index_dir(CONTENT_TYPE, to_safe_dir_name(BOOK_NAME))
    path = index_dir / "chunks.json"
    if not path.exists():
        raise FileNotFoundError(f"未找到索引数据: {path}（请先运行 python script/test_module_rag.py build 构建）")
    return json.loads(path.read_text(encoding="utf-8"))


def load_from_parse() -> list:
    """实时解析模组 PDF 后分块（入库前检查用）。"""
    from core.module_parser import parse_module
    from core.module_chunker import module_to_chunks
    book = parse_module(PDF_PATH)
    cr = module_to_chunks(book)
    records = []
    for c in cr.chunks:
        records.append({
            "id": c.id, "text": c.text, "page": c.page,
            "chapter": c.chapter or "", "section": c.section or "",
            "meta": c.meta, "is_parent": False,
        })
    return records


def _stage(rec) -> str:
    return rec.get("meta", {}).get("stage", "")


def _scene(rec) -> str:
    return rec.get("meta", {}).get("scene_label", "")


def _type(rec) -> str:
    return rec.get("meta", {}).get("block_type", "")


def _audience(rec) -> str:
    return rec.get("meta", {}).get("audience", "")


# ---------------------------------------------------------------------------
# 输出
# ---------------------------------------------------------------------------
def print_scene_overview(records):
    """场景树概览：按场景分组统计（排除父文档标题块）。"""
    # 排除父文档（is_parent 为章节标题，非内容块）
    content = [r for r in records if not r.get("is_parent")]
    groups = {}
    for r in content:
        key = (r.get("meta", {}).get("scene_id", ""),
               _scene(r) or _stage(r))
        groups.setdefault(key, []).append(r)
    print(f"\n共 {len(records)} 个块（内容 {len(content)}，父文档 "
          f"{len(records) - len(content)}），分布在 {len(groups)} 个场景：\n")
    print(f"{'场景ID':<8}{'场景':<24}{'阶段':<12}{'块数':<6}")
    print("-" * 56)
    for (sid, scene), items in sorted(groups.items(),
                                      key=lambda kv: (kv[0][0], kv[0][1])):
        cond = sum(1 for it in items if it.get("meta", {}).get("conditions"))
        marker = " *" if cond else ""
        print(f"{sid:<8}{scene:<24}{_stage(items[0]):<12}{len(items):<6}{marker}")
    print("\n(*) 标注含多级披露条件（防剧透块）")


def print_chunks(records, title="分块详情", include_parent=False):
    """打印块详情（含元数据）。默认排除父文档标题块。"""
    if not include_parent:
        records = [r for r in records if not r.get("is_parent")]
    print(f"\n── {title} ── 共 {len(records)} 块 ──\n")
    for i, r in enumerate(records):
        meta = r.get("meta", {})
        tlabel = TYPE_LABELS.get(_type(r), _type(r))
        conds = meta.get("conditions", [])
        auto_conds = meta.get("auto_conditions", [])
        flags = []
        if conds:
            flags.append(f"条件×{len(conds)}")
        if auto_conds:
            flags.append(f"自动条件×{len(auto_conds)}")
        flag_txt = " | " + ", ".join(flags) if flags else ""
        print(f"[{i+1}] {r['id']}")
        print(f"    场景: {_scene(r)} | 阶段: {_stage(r)} | "
              f"类型: {tlabel} | 视角: {_audience(r)} | 页码: {r.get('page')} "
              f"| 层级: {meta.get('disclosure_level', 1)}{flag_txt}")
        if conds:
            for c in conds:
                print(f"        ⚠ 条件: {c.get('id')} ({c.get('desc','')})")
        if auto_conds:
            for c in auto_conds:
                print(f"        ~ 自动条件(建议,不生效): {c.get('id')} ({c.get('desc','')})")
        text = r.get("text", "").strip()
        print("    ── 文本 ──")
        for ln in text.splitlines():
            print(f"       {ln}")
        print()
        if i == 49 and len(records) > 50:
            print(f"  ... 仅显示前 50 块（共 {len(records)} 块）")
            break


# ---------------------------------------------------------------------------
# 交互主循环
# ---------------------------------------------------------------------------
def repl(records_source):
    source = records_source
    records = source()
    print(f"\n模组分块查阅工具 | {BOOK_NAME}")
    print(f"数据源: {'real(已建索引)' if source is load_from_index else 'parse(实时解析)'} | "
          f"共 {len(records)} 块 | 输入 help 查看命令")

    filtered = records  # 当前过滤视图

    while True:
        try:
            cmd = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n退出")
            break

        if not cmd:
            print_scene_overview(filtered)
            continue

        parts = cmd.split(maxsplit=1)
        op = parts[0].lower()
        arg = parts[1] if len(parts) > 1 else ""

        if op in ("quit", "exit", "q"):
            print("退出")
            break
        elif op in ("help", "h"):
            print(__doc__.split("交互命令：")[1])
        elif op == "list":
            print_scene_overview(filtered)
        elif op == "scene":
            if not arg:
                print("用法: scene <scene_id>，如 scene S-03")
                continue
            sub = [r for r in filtered if r.get("meta", {}).get("scene_id") == arg
                   or _scene(r) == arg]
            print_chunks(sub, f"场景 {arg}")
        elif op == "stage":
            sub = [r for r in records if _stage(r) == arg]
            filtered = sub
            print_chunks(sub, f"阶段 {arg} 的块")
        elif op == "type":
            sub = [r for r in records if _type(r) == arg]
            filtered = sub
            print_chunks(sub, f"类型 {arg} 的块")
        elif op == "audience":
            sub = [r for r in records if _audience(r) == arg]
            filtered = sub
            print_chunks(sub, f"视角 {arg} 的块")
        elif op == "grep":
            sub = [r for r in records if arg in r.get("text", "")]
            print_chunks(sub, f"包含「{arg}」的块")
        elif op == "cond":
            sub = [r for r in records if r.get("meta", {}).get("conditions")
                   or r.get("meta", {}).get("auto_conditions")]
            print_chunks(sub, "带条件/自动条件（可能需多级披露）的块")
        elif op == "plain":
            sub = [r for r in records if not r.get("meta", {}).get("conditions")
                   and not r.get("meta", {}).get("auto_conditions")]
            print_chunks(sub, "无条件（普通可见）的块")
        elif op == "reset":
            filtered = records
            print("已重置过滤")
        elif op == "source":
            if arg == "parse":
                source = load_from_parse
            elif arg == "real":
                source = load_from_index
            else:
                print("用法: source real|parse")
                continue
            records = source()
            filtered = records
            print(f"已切换数据源，共 {len(records)} 块")
        elif op == "all":
            print_chunks(filtered, "全部块")
        else:
            print(f"未知命令: {op}（输入 help 查看用法）")


# ---------------------------------------------------------------------------
# 单次命令模式
# ---------------------------------------------------------------------------
def one_shot(source, *cmds):
    records = source()
    for cmd in cmds:
        parts = cmd.split(maxsplit=1)
        op = parts[0].lower()
        arg = parts[1] if len(parts) > 1 else ""
        if op == "list":
            print_scene_overview(records)
        elif op == "scene":
            sub = [r for r in records if r.get("meta", {}).get("scene_id") == arg
                   or _scene(r) == arg]
            print_chunks(sub, f"场景 {arg}")
        elif op == "stage":
            sub = [r for r in records if _stage(r) == arg]
            print_chunks(sub, f"阶段 {arg} 的块")
        elif op == "grep":
            sub = [r for r in records if arg in r.get("text", "")]
            print_chunks(sub, f"包含「{arg}」的块")
        elif op == "cond":
            print_chunks([r for r in records if r.get("meta", {}).get("conditions")
                          or r.get("meta", {}).get("auto_conditions")],
                         "带条件/自动条件的块")
        else:
            print(f"未知命令: {cmd}")


if __name__ == "__main__":
    # 解析命令行：--mode real|parse 与单次命令（如 `scene S-01` 为一条命令）
    args = sys.argv[1:]
    use_parse = "--mode" in args or "parse" in args
    mode_tokens = ("--mode", "parse", "real")
    cmds = [a for a in args if a not in mode_tokens]
    src = load_from_parse if use_parse else load_from_index
    if cmds:
        one_shot(src, " ".join(cmds))
    else:
        repl(src)
