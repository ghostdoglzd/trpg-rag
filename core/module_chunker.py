# -*- coding: utf-8 -*-
"""模组分块入库：把 ModuleBook 转成可复用 IndexBuilder 的 ChunkResult。

每个 ModuleChunk 的每个 DisclosureLevel 生成一条可检索记录，并在
Chunk.meta 中携带完整的模组元数据（scene/stage/audience/level/conditions），
以便检索层按可见性过滤器做硬过滤。

模组 chunk 的 chapter/section 编码：
  - chapter = scene_label（如 "第一场·冲突与合作"）
  - section = "<block_type>#<sequence>"
"""
from typing import List

from core.chunker import Chunk, ChunkResult
from core.module_model import DisclosureLevel, ModuleBook


def module_to_chunks(book: ModuleBook) -> ChunkResult:
    """ModuleBook → ChunkResult（供 IndexBuilder 向量化入库）。"""
    result = ChunkResult()
    counter = 0

    for mc in book.chunks:
        # 每个披露层级一条记录
        for lv in (mc.disclosure_levels or [DisclosureLevel(level=1, text=mc.text)]):
            counter += 1
            cid = f"{mc.id}_L{lv.level}"
            text = lv.text or mc.text
            # 正式条件（GM/LLM 标注确认，非 auto_ 前缀）才参与防剧透过滤；
            # 自动抽取条件（auto_ 前缀）不可靠，仅作标注参考，不干预检索。
            formal = [c for c in lv.conditions if not c.id.startswith("auto_")]
            auto = [c for c in lv.conditions if c.id.startswith("auto_")]
            result.chunks.append(Chunk(
                id=cid,
                text=text,
                page=mc.page,
                chapter=mc.scene_label,
                section=f"{mc.block_type}#{mc.sequence}",
                meta={
                    "content_type": "module",
                    "scene_id": mc.scene_id,
                    "scene_label": mc.scene_label,
                    "stage": mc.stage,
                    "audience": mc.audience,
                    "block_type": mc.block_type,
                    "sequence": mc.sequence,
                    "location_text": mc.location_text,
                    "npc_ids": mc.npc_ids,
                    "disclosure_level": lv.level,
                    "is_background": mc.is_background,
                    "conditions": [_cond_to_dict(c) for c in formal],
                    "auto_conditions": [_cond_to_dict(c) for c in auto],
                },
            ))

    # 无披露层级时兜底
    if not result.chunks:
        return result

    # 父文档：以场景为父（供父子文档上下文补全）
    seen_scenes = {}
    for mc in book.chunks:
        if mc.scene_id not in seen_scenes:
            seen_scenes[mc.scene_id] = mc
    parent_counter = 0
    for mc in seen_scenes.values():
        parent_counter += 1
        parent = Chunk(
            id=f"mp{parent_counter}",
            text=mc.scene_label,
            page=mc.page,
            chapter=mc.scene_label,
            section=None,
            meta={"content_type": "module", "scene_id": mc.scene_id,
                  "stage": mc.stage},
        )
        result.parents.append(parent)
    return result


def _cond_to_dict(c) -> dict:
    return {
        "id": c.id, "type": c.type, "desc": c.desc,
        "skill": c.skill, "required_result": c.required_result, "target": c.target,
    }
