#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""在当前训练折内按 parcel 和 capability 分析的默认规则筛选指标。"""

from typing import Dict, List

import numpy as np
from scipy.stats import ttest_ind

from feature_extractor import IndicatorConfig


def _activation_indicators(correct, incorrect, key, names):
    """按激活差绝对值排序，保留前 20 项及其余通过 Welch 检验的项。"""
    x = np.stack([s[key] for s in correct])
    y = np.stack([s[key] for s in incorrect])
    delta = y.mean(axis=0) - x.mean(axis=0)
    p = ttest_ind(y, x, axis=0, equal_var=False).pvalue
    ranked = np.argsort(np.abs(delta))[::-1]
    candidates = [i for rank, i in enumerate(ranked) if rank < 20 or p[i] < 0.05]
    positive = [names[i] for i in candidates if delta[i] > 0][:10]
    negative = [names[i] for i in candidates if delta[i] < 0][:10]
    return positive, negative


def _connection_indicators(correct, incorrect, key, names):
    """逐行检查连接矩阵上三角，避免复制整折的所有连接矩阵。"""
    positive, negative = [], []
    for i in range(len(names) - 1):
        x = np.stack([s[key][i, i + 1:] for s in correct])
        y = np.stack([s[key][i, i + 1:] for s in incorrect])
        delta = y.mean(axis=0) - x.mean(axis=0)
        p = ttest_ind(y, x, axis=0, equal_var=True).pvalue
        for offset in np.flatnonzero(p < 0.05):
            pair = (names[i], names[i + 1 + offset])
            if delta[offset] > 0:
                positive.append((delta[offset], pair))
            elif delta[offset] < 0:
                negative.append((delta[offset], pair))

    positive.sort(key=lambda item: item[0], reverse=True)
    negative.sort(key=lambda item: item[0])
    return [pair for _, pair in positive[:25]], [pair for _, pair in negative[:25]]


def build_training_indicator(correct: List[Dict], incorrect: List[Dict],
                             cap_names: List[str]) -> IndicatorConfig:
    """只接收训练折的两组样本。差值方向为 incorrect 减 correct。"""
    if min(len(correct), len(incorrect)) < 2:
        raise ValueError("每个训练折的两类样本均需至少两条，才能筛选指标")
    parcels = range(len(correct[0]["a"]))
    pos_parcels, neg_parcels = _activation_indicators(correct, incorrect, "a", parcels)
    pos_caps, neg_caps = _activation_indicators(correct, incorrect, "c", cap_names)
    pos_pairs, neg_pairs = _connection_indicators(correct, incorrect, "F", parcels)
    pos_cap_pairs, neg_cap_pairs = _connection_indicators(correct, incorrect, "G", cap_names)
    return IndicatorConfig(
        pos_parcels=pos_parcels,
        neg_parcels=neg_parcels,
        pos_capabilities=pos_caps,
        neg_capabilities=neg_caps,
        wrong_path_pairs=pos_pairs,
        true_path_pairs=neg_pairs,
        wrong_capability_pairs=pos_cap_pairs,
        true_capability_pairs=neg_cap_pairs,
    )
