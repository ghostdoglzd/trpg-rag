# -*- coding: utf-8 -*-
"""模组标注审阅 CLI：供 GM（或 LLM 扮演的 GM）在准备阶段逐块决策。

对每个 chunk，决定其**视角（是否可暴露给玩家）与解锁条件**：
  - expose: 是否可暴露给玩家。否 → 该块标记为主持人专用，玩家检索不可见。
  - conditions: 需要满足什么条件（多级披露）才可披露给玩家。

数据来源：
  - 实时解析模组 PDF（默认）
  - 或加载已保存的标注文件继续审阅

标注结果独立保存（不破坏解析结果），供后续入库（module_chunker）时应用。

用法：
  python script/annotate_module.py                        # 交互审阅全部待标注块
  python script/annotate_module.py list                   # 仅列出待标注块
  python script/annotate_module.py decide <id> expose=n audience=主持人 conds=.. 
  python script/annotate_module.py --llm                  # 用 LLM 辅助生成建议

交互命令：
  y / n              是否可暴露给玩家（y=all，n=主持人专用）
  c <条件描述>        追加解锁条件（如：c 侦查成功,skill=侦查）
  d                  删除全部条件（改为无条件可见）
  a <视角>            手动指定视角（all / 主持人）
  s                  保存并进入下一块
  q                  保存并退出
"""
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv
load_dotenv()

from config import DEFAULT_CONFIG
from core.module_annotator import Annotation, ModuleAnnotator
from core.module_model import Condition, ModuleChunk
from core.module_parser import parse_module

# ---------------------------------------------------------------------------
# 可修改的配置（对齐 test_module_rag.py）
# ---------------------------------------------------------------------------
PDF_PATH = "data/modules/黑水溪/[COC模组翻译]黑水溪-Blackwater Creek.pdf"
BOOK_NAME = "黑水溪"
# 标注结果保存位置（独立于解析结果）
ANNOTATION_OUT = "data/modules/annotations_黑水溪.json"

TYPE_LABELS = {
    "narrative": "叙事", "dialogue": "对白", "gm_guide": "主持人引导",
    "setting": "设定", "action_note": "动作注记", "handout": "材料",
}


def print_chunk_view(v: dict, ann=None):
    """打印一个 chunk 的审阅视图。"""
    tlabel = TYPE_LABELS.get(v["block_type"], v["block_type"])
    print(f"\n[{v['id']}]  场景: {v['scene']} | 阶段: {v['stage']}")
    print(f"    类型: {tlabel} | 序列: {v['sequence']} | 地点: {v['location_text']}")
    print(f"    当前视角: {v['audience']}")
    if ann:
        print(f"    标注: 暴露={ann.expose_to_player} "
              f"→ 视角={ann.effective_audience(v['audience'])}"
              + (f" | 条件×{len(ann.conditions)}" if ann.conditions else ""))
    if v.get("auto_conditions"):
        print(f"    ~ 自动建议条件: "
              + ", ".join(f"{x['id']}({x['desc']})" for x in v["auto_conditions"]))
    print("    ── 文本 ──")
    for ln in v["text"].splitlines():
        print(f"       {ln}")


def interactive(annotator: ModuleAnnotator):
    """交互式逐个审阅待标注块。"""
    pending = [v for v in annotator.list_chunks()
               if annotator.get_annotation(v["id"]) is None]
    if not pending:
        pending = annotator.list_chunks()
    print(f"\n待审阅块: {len(pending)}（标注进度: {annotator.stats()}）")
    print("对每个块输入决策。输入 help 查看命令。")

    for v in pending:
        existing = annotator.get_annotation(v["id"])
        print_chunk_view(v, existing)
        ann = existing or Annotation(chunk_id=v["id"])
        changed = False
        while True:
            try:
                cmd = input(f"\n  {v['id']} 决策 > ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\n保存并退出")
                annotator.save(ANNOTATION_OUT)
                return
            if cmd in ("q", "quit"):
                annotator.save(ANNOTATION_OUT)
                print("已保存")
                return
            if cmd in ("help", "h"):
                print(__doc__.split("交互命令：")[1])
                continue
            if cmd in ("y", "Y", "yes"):
                ann.expose_to_player = True
                ann.audience = ""
                changed = True
                print("  → 已设为可暴露给玩家（视角 all）")
            elif cmd in ("n", "N", "no"):
                ann.expose_to_player = False
                ann.audience = ""
                changed = True
                print("  → 已设为主持人专用（视角 主持人）")
            elif cmd.startswith("c "):
                desc = cmd[2:].strip()
                cond = Condition(id=f"gm_{len(ann.conditions) + 1}",
                                 desc=desc, type="action")
                ann.conditions.append({
                    "id": cond.id, "type": cond.type, "desc": cond.desc,
                    "skill": cond.skill, "required_result": cond.required_result,
                    "target": cond.target,
                })
                changed = True
                print(f"  → 已添加条件: {desc}")
            elif cmd == "d":
                ann.conditions = []
                changed = True
                print("  → 已清空条件（无条件可见）")
            elif cmd.startswith("a "):
                ann.audience = cmd[2:].strip()
                changed = True
                print(f"  → 已指定视角: {ann.audience}")
            elif cmd == "s":
                break  # 保存并进入下一块
            else:
                print("  未知命令（help 查看）")
                continue
        # 记录并保存决策
        annotator.decide(v["id"],
                         expose_to_player=ann.expose_to_player,
                         audience=ann.audience,
                         conditions=[Condition(**c) for c in ann.conditions],
                         note=ann.note)
        annotator.save(ANNOTATION_OUT)  # 每块即时保存，防丢失

    print(f"\n全部审阅完成。保存到 {ANNOTATION_OUT}")
    annotator.save(ANNOTATION_OUT)


def llm_suggest(annotator: ModuleAnnotator, v: dict):
    """用 LLM（扮演 GM）对单个 chunk 生成标注建议。"""
    from core.module_annotator import llm_annotate_block
    from core.module_model import DisclosureLevel

    mc = ModuleChunk(id=v["id"], text=v["text"], scene_id="",
                     scene_label=v["scene"], stage=v["stage"],
                     block_type=v["block_type"], audience=v["audience"])
    result = llm_annotate_block(mc, DEFAULT_CONFIG.llm, title=BOOK_NAME)
    levels = []
    for lv in result.get("levels", []):
        conds = [Condition(**c) for c in lv.get("conditions", [])]
        levels.append(DisclosureLevel(level=lv.get("level", 1), conditions=conds,
                                      text=lv.get("text", "")))
    return levels


def main():
    book = parse_module(PDF_PATH)
    annotator = ModuleAnnotator(book)
    # 尝试加载已有标注
    if Path(ANNOTATION_OUT).exists():
        annotator.load(ANNOTATION_OUT)
        print(f"已加载 {annotator.stats()['annotated']} 条既有标注")

    args = sys.argv[1:]
    if "list" in args:
        pending = [v for v in annotator.list_chunks()
                   if annotator.get_annotation(v["id"]) is None]
        print(f"\n待标注块: {len(pending)} / {annotator.stats()['total']}")
        for v in pending:
            print(f"  [{v['id']}|{v['stage']}|{v['block_type']}] "
                  f"{v['text'][:40]}")
        return

    if "decide" in args:
        # 单次决策：annotate_module.py decide <id> expose=n audience=主持人
        idx = args.index("decide")
        cid = args[idx + 1]
        opts = args[idx + 2:]
        kw = {}
        for o in opts:
            if o.startswith("expose="):
                kw["expose_to_player"] = o.split("=")[1] == "true"
            elif o.startswith("audience="):
                kw["audience"] = o.split("=")[1]
        ok = annotator.decide(cid, **kw)
        print("决策成功" if ok else f"未找到 chunk {cid}")
        annotator.save(ANNOTATION_OUT)
        return

    if "--llm" in args:
        print("LLM 辅助模式：对每个待标注块生成建议后由你确认。")
        for v in annotator.list_chunks():
            if annotator.get_annotation(v["id"]) is not None:
                continue
            print_chunk_view(v)
            levels = llm_suggest(annotator, v)
            print("  LLM 建议: " + (
                ", ".join(f"L{lv.level}:{len(lv.conditions)}条件" for lv in levels)
                if levels else "无条件可见"))
            r = input("  采纳? (y/编辑/回车跳过) > ").strip()
            if r == "y" and levels:
                from core.module_annotator import set_chunk_disclosure
                set_chunk_disclosure(annotator.book, v["id"], levels)
        annotator.save(ANNOTATION_OUT)
        return

    interactive(annotator)


if __name__ == "__main__":
    main()
