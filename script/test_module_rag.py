# -*- coding: utf-8 -*-
"""模组 RAG 测试程序（与 script/evaluate.py 形式统一：一次性只测一个模组）。

验证模组 RAG 的核心能力（与规则书 RAG 的关键区别）：
  A. 解析与结构     —— 模组 PDF 能否解析出场景树 / stage / 块类型
  B. 防剧透过滤     —— 玩家推进到某阶段时，未解锁阶段的内容绝不进入结果（硬约束）
  C. 多级披露       —— 满足条件（检定成功/动作）后才解锁更高级信息
  D. GM 全量检索    —— 主持人全知，无 filter 时能看到全部阶段（供准备/前瞻调整）
  E. 真实检索质量   —— （需建索引 + embedding）检索命中，含防剧透断言

用法：
  python script/test_module_rag.py           # 只跑离线测试（A-D，快，无 API 依赖）
  python script/test_module_rag.py build     # 先建索引，再跑全部（含 E）

测试数据：从下方 TEST_SET 指定的纯数据集文件读取（benchmarks/module_test_*.json）。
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
from core.module_model import VisibilityFilter
from core.module_parser import parse_module
from core.module_chunker import module_to_chunks

# ---------------------------------------------------------------------------
# 可修改的配置（适配你要测试的模组）
# ---------------------------------------------------------------------------
PDF_PATH = "data/modules/黑水溪/[COC模组翻译]黑水溪-Blackwater Creek.pdf"
BOOK_NAME = "黑水溪"
PLOT_STAGES = ["引入调查员", "地点1", "地点2", "地点3", "地点4", "地点5",
               "地点6", "地点7", "地点8", "地点9", "结局"]
MIN_SCENES = 10
TEST_SET = "benchmarks/module_test_黑水溪.json"
CONTENT_TYPE = ContentType.MODULE
TOP_K = 5


# ---------------------------------------------------------------------------
# 轻量测试框架
# ---------------------------------------------------------------------------
class Tester:
    def __init__(self):
        self.passed = 0
        self.failed = 0
        self.results = []  # (name, ok, detail)

    def check(self, name: str, condition: bool, detail: str = ""):
        ok = bool(condition)
        if ok:
            self.passed += 1
        else:
            self.failed += 1
        self.results.append((name, ok, detail))

    def section(self, title: str):
        print(f"\n{'='*70}\n{title}\n{'='*70}")

    def report(self) -> int:
        print(f"\n{'='*70}")
        print(f"测试完成: PASS {self.passed} / FAIL {self.failed}")
        print(f"{'='*70}")
        for name, ok, detail in self.results:
            mark = "PASS" if ok else "FAIL"
            extra = f"  [{detail}]" if detail and not ok else ""
            print(f"  [{mark}] {name}{extra}")
        return 0 if self.failed == 0 else 1


t = Tester()


# ---------------------------------------------------------------------------
# 测试数据加载
# ---------------------------------------------------------------------------
def load_test_set() -> dict:
    """从 TEST_SET 读取该模组的纯测试数据集。"""
    path = ROOT / TEST_SET
    if not path.exists():
        raise FileNotFoundError(f"缺少模组测试数据集: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    # 数据集里的 plot_stages 优先级高于代码配置（便于调整而不改代码）
    if data.get("plot_stages"):
        global PLOT_STAGES
        PLOT_STAGES = data["plot_stages"]
    return data


# ---------------------------------------------------------------------------
# A. 解析与结构测试
# ---------------------------------------------------------------------------
def test_parsing():
    t.section("A. 解析与结构测试")
    book = parse_module(PDF_PATH)
    t.check("模组解析成功", BOOK_NAME in book.title, f"title={book.title}")
    t.check("场景数达到预期", len(book.scenes) >= MIN_SCENES,
            f"scenes={len(book.scenes)}")
    # 解析器自动识别的剧情阶段应覆盖数据集声明的情节阶段
    t.check("剧情阶段覆盖完整", set(PLOT_STAGES) <= set(book.plot_stages),
            f"缺少={set(PLOT_STAGES) - set(book.plot_stages)}, plot={book.plot_stages}")
    # 背景阶段应与剧情阶段无交集（防剧透 stage_order 干净）
    t.check("背景与剧情阶段不混淆",
            not (set(book.background_stages) & set(book.plot_stages)),
            f"bg={book.background_stages}, plot={book.plot_stages}")

    cr = module_to_chunks(book)
    t.check("产出信息块", len(cr.chunks) > 30, f"chunks={len(cr.chunks)}")
    t.check("每块都带 stage", all(c.meta.get("stage") for c in cr.chunks))
    t.check("每块都带 scene_id", all(c.meta.get("scene_id") for c in cr.chunks))
    t.check("每块都带 audience", all(c.meta.get("audience") for c in cr.chunks))
    t.check("每块都带 block_type", all(c.meta.get("block_type") for c in cr.chunks))
    t.check("每块都带 conditions 字段", all("conditions" in c.meta for c in cr.chunks))
    return book, cr


# ---------------------------------------------------------------------------
# B. 防剧透过滤测试（核心）
# ---------------------------------------------------------------------------
def test_no_spoiler(book, cr):
    t.section("B. 防剧透过滤测试（核心）")
    plot = book.plot_stages or PLOT_STAGES

    first = plot[0]
    vf0 = VisibilityFilter(stage=first, stage_order=plot,
                           audience="all", met_conditions=set())
    visible0 = [c for c in cr.chunks if vf0.is_visible(c.meta)]
    seen0 = set(c.meta["stage"] for c in visible0)
    later = set(plot[1:])
    t.check(f"玩家({first})：看不到后续阶段", not (seen0 & later),
            f"可见stages={seen0}")

    mid = plot[len(plot) // 2]
    vfm = VisibilityFilter(stage=mid, stage_order=plot,
                           audience="all", met_conditions=set())
    visible_m = [c for c in cr.chunks if vfm.is_visible(c.meta)]
    seen_m = set(c.meta["stage"] for c in visible_m)
    reached = set(plot[:plot.index(mid) + 1])
    t.check(f"玩家({mid})：能看到已到达阶段", reached <= seen_m,
            f"可见stages={seen_m}")
    t.check(f"玩家({mid})：看不到后续阶段",
            not (seen_m & set(plot[plot.index(mid) + 1:])), f"可见stages={seen_m}")

    def count_visible(stage):
        vf = VisibilityFilter(stage=stage, stage_order=plot,
                              audience="all", met_conditions=set())
        return sum(1 for c in cr.chunks if vf.is_visible(c.meta))
    counts = [count_visible(s) for s in plot]
    t.check("可见块数随阶段单调不减",
            all(counts[i] <= counts[i+1] for i in range(len(counts)-1)),
            f"counts={counts}")


# ---------------------------------------------------------------------------
# C. 多级披露测试
# ---------------------------------------------------------------------------
def test_multilevel(book):
    t.section("C. 多级披露测试")
    plot = book.plot_stages or PLOT_STAGES
    some_stage = plot[len(plot) // 2]

    meta = {
        "stage": some_stage, "scene_id": "S-X", "audience": "all",
        "block_type": "narrative", "sequence": 3, "location_text": "某地",
        "disclosure_level": 2,
        "conditions": [
            {"id": "check_侦查", "type": "check", "desc": "侦查成功",
             "skill": "侦查", "required_result": "success"},
            {"id": "action_调查", "type": "action", "desc": "玩家深入调查", "target": "证据"},
        ],
    }
    vf0 = VisibilityFilter(stage=some_stage, stage_order=plot,
                           audience="all", met_conditions=set())
    t.check("条件未满足：真相块不可见", not vf0.is_visible(meta), "（防剧透）")
    vf1 = VisibilityFilter(stage=some_stage, stage_order=plot,
                           audience="all", met_conditions={"check_侦查"})
    t.check("仅满足一个条件：仍不可见", not vf1.is_visible(meta))
    vf2 = VisibilityFilter(stage=some_stage, stage_order=plot, audience="all",
                           met_conditions={"check_侦查", "action_调查"})
    t.check("满足全部条件：完全解锁",
            vf2.is_visible(meta) and vf2.resolved_level(meta) == 2,
            f"level={vf2.resolved_level(meta)}")

    plain_meta = {"stage": some_stage, "scene_id": "S-Y", "audience": "all",
                  "block_type": "narrative", "sequence": 1, "location_text": "某地",
                  "disclosure_level": 1, "conditions": []}
    vfp = VisibilityFilter(stage=some_stage, stage_order=plot,
                           audience="all", met_conditions=set())
    t.check("无条件块直接可见", vfp.is_visible(plain_meta))


# ---------------------------------------------------------------------------
# D. GM 全量检索测试
# ---------------------------------------------------------------------------
def test_gm_full(book, cr):
    t.section("D. GM 全量检索测试")
    vf_gm = VisibilityFilter(audience="主持人", met_conditions=set())
    visible = [c for c in cr.chunks if vf_gm.is_visible(c.meta)]
    t.check("GM 全量可见所有块", len(visible) == len(cr.chunks),
            f"{len(visible)}/{len(cr.chunks)}")
    t.check("GM 能看到全部 stage",
            set(c.meta["stage"] for c in visible) == set(book.stages),
            f"stages={set(c.meta['stage'] for c in visible)}")
    t.check("GM 能看带条件的真相（全知）",
            vf_gm.is_visible({"stage": "X", "scene_id": "S", "audience": "all",
                              "disclosure_level": 2, "conditions": [{"id": "y"}],
                              "location_text": "a"}))


# ---------------------------------------------------------------------------
# E. 真实检索质量测试（可选，需建索引 + embedding）
# ---------------------------------------------------------------------------
def test_retrieval(book, cr, test_set):
    t.section("E. 真实检索质量测试")
    from core.indexer import IndexBuilder
    from core.retriever import Retriever, clear_retriever_cache

    builder = IndexBuilder(DEFAULT_CONFIG, content_type=CONTENT_TYPE)
    result = builder.build(BOOK_NAME, cr, source_pdf=PDF_PATH)
    t.check("模组索引构建成功", isinstance(result, dict) and "chunks" in result,
            f"chunks={result.get('chunks')}")

    retriever = Retriever(DEFAULT_CONFIG, BOOK_NAME, content_type=CONTENT_TYPE)
    plot = book.plot_stages or PLOT_STAGES

    for item in test_set.get("queries", []):
        q = item["query"]
        # expected 是该查询应命中的阶段（用于防剧透）
        expected_stages = item.get("expected", [])
        hit_stage = expected_stages[0] if expected_stages else plot[0]

        gm_res = retriever.retrieve_dicts(q, top_k=TOP_K, visible_filter=None)
        t.check(f"GM 全量检索命中「{q}」", len(gm_res) > 0, f"results={len(gm_res)}")

        # 背景/设定查询：无时间线，背景块始终可见，无需阶段防剧透断言
        if hit_stage not in plot:
            t.check(f"背景查询({hit_stage})可见「{q}」",
                    any(r.get("meta", {}).get("stage") == hit_stage
                        for r in gm_res), "背景块应始终可检索")
            continue

        vf = VisibilityFilter(stage=hit_stage, stage_order=plot,
                              audience="all", met_conditions=set())
        pl_res = retriever.retrieve_dicts(q, top_k=TOP_K, visible_filter=vf)
        violated = [
            r for r in pl_res
            if r.get("meta", {}).get("stage")
            and r["meta"]["stage"] in plot
            and plot.index(r["meta"]["stage"]) > plot.index(hit_stage)
        ]
        t.check(f"玩家({hit_stage})检索无剧透：{q}", len(violated) == 0,
                f"违规={[v['meta'].get('stage') for v in violated]}")

    clear_retriever_cache(BOOK_NAME, content_type=CONTENT_TYPE)


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------
def main():
    build_first = len(sys.argv) > 1 and sys.argv[1] == "build"
    test_set = load_test_set()

    print(f"模组 RAG 测试程序 | {BOOK_NAME}")
    print(f"PDF: {PDF_PATH}")
    print(f"测试数据集: {TEST_SET}")

    book, cr = test_parsing()
    test_no_spoiler(book, cr)
    test_multilevel(book)
    test_gm_full(book, cr)

    from core.indexer import to_safe_dir_name
    module_index_dir = DEFAULT_CONFIG.book_index_dir(
        CONTENT_TYPE, to_safe_dir_name(BOOK_NAME))
    if build_first or (module_index_dir / "faiss.index").exists():
        test_retrieval(book, cr, test_set)
    else:
        print("\n(跳过 E. 真实检索测试：索引未构建。运行 `python script/test_module_rag.py build` 构建后测试)")

    return t.report()


if __name__ == "__main__":
    sys.exit(main())
