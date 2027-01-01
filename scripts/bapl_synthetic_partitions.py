"""Deterministic synthetic BAPL corpus with disjoint lexical-combination splits.

This generator is a mechanism diagnostic only; it is not a natural-language corpus.
"""
from __future__ import annotations

import itertools
import random
from typing import NamedTuple


class SyntheticBAPLPartitions(NamedTuple):
    train: list[str]
    scoring: list[str]
    adaptation: list[str]
    heldout: list[str]


_SUBJECTS = (
    "模型", "系统", "引擎", "程序", "网络", "设备", "智能体", "算法",
)
_CONTEXTS = (
    "上下文", "观测", "输入", "历史", "证据", "状态", "信号", "环境",
)
_OUTCOMES = (
    "预测结果", "更新判断", "保留信息", "调整参数", "检查变化", "输出结论",
    "学习结构", "评估风险",
)
_TEMPLATES = (
    "当{subject}读取{context}时，{subject}需要{outcome}。",
    "{context}发生变化后，{subject}会{outcome}。",
    "{subject}依据{context}来{outcome}。",
)


def build_synthetic_bapl_partitions(seed: int = 1729) -> SyntheticBAPLPartitions:
    """Return four document-disjoint and combination-disjoint partitions."""
    combinations = list(itertools.product(_SUBJECTS, _CONTEXTS, _OUTCOMES, range(len(_TEMPLATES))))
    rng = random.Random(seed)
    rng.shuffle(combinations)
    n = len(combinations)
    cuts = (int(n * 0.50), int(n * 0.66), int(n * 0.83), n)
    groups = [combinations[:cuts[0]], combinations[cuts[0]:cuts[1]],
              combinations[cuts[1]:cuts[2]], combinations[cuts[2]:cuts[3]]]

    def render(rows):
        return [
            _TEMPLATES[template].format(subject=subject, context=context, outcome=outcome)
            for subject, context, outcome, template in rows
        ]

    partitions = SyntheticBAPLPartitions(*(render(group) for group in groups))
    flattened = [text for group in partitions for text in group]
    if len(flattened) != len(set(flattened)):
        raise AssertionError("synthetic split contains duplicate documents")
    if any(not group for group in partitions):
        raise AssertionError("every synthetic partition must be non-empty")
    return partitions
