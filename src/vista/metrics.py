"""Original VISTA scoring functions, extracted from the research implementation.

The historical name compute_js_divergence returns normalized JS DISTANCE:
scipy.spatial.distance.jensenshannon / sqrt(log(2)).
"""
from __future__ import annotations
from typing import List, Dict, Tuple, Set, Any
import numpy as np
from scipy.spatial.distance import jensenshannon


def compute_semantic_entropy(cluster_sizes: List[int], n_total: int) -> float:
    """
    计算语义熵
    SE = -Σ P(Ci) log P(Ci)
    """
    if n_total == 0:
        return 0.0

    entropy = 0.0
    for size in cluster_sizes:
        if size > 0:
            p = size / n_total
            entropy -= p * np.log(p)

    return entropy

def compute_confidence(cluster_sizes: List[int], n_total: int) -> float:
    """
    计算置信度
    Confidence = 0.5 × (1 - SE/log(n)) + 0.5 × (|C_max|/n)
    """
    if n_total == 0:
        return 0.0

    se = compute_semantic_entropy(cluster_sizes, n_total)
    max_cluster_size = max(cluster_sizes) if cluster_sizes else 0

    # 归一化熵
    max_entropy = np.log(n_total) if n_total > 1 else 1.0
    normalized_entropy = se / max_entropy if max_entropy > 0 else 0.0

    # 最大簇占比
    cluster_dominance = max_cluster_size / n_total

    confidence = 0.5 * (1 - normalized_entropy) + 0.5 * cluster_dominance

    return confidence

def compute_js_divergence(dist1: np.ndarray, dist2: np.ndarray) -> float:
    """
    计算 Jensen-Shannon 散度并归一化到[0,1]

    使用JS divergence而不是平方，并normalize到[0,1]范围
    JS divergence的最大值是sqrt(ln(2)) ≈ 0.833
    """
    # 添加小的平滑值避免 log(0)
    epsilon = 1e-10
    dist1 = dist1 + epsilon
    dist2 = dist2 + epsilon

    # 归一化
    dist1 = dist1 / dist1.sum()
    dist2 = dist2 / dist2.sum()

    # 计算JS divergence（不平方）
    js_div = jensenshannon(dist1, dist2)

    # Normalize到[0,1]，JS divergence的最大值是sqrt(ln(2))
    max_js = np.sqrt(np.log(2))  # ≈ 0.833

    return js_div / max_js

def process_single_task(
    task_id: int,
    category_topic: str,
    image_idx: int,
    prompt_idx: int,
    model_responses: Dict[str, List[str]],
    clusterer: Any,
) -> Dict:
    """
    处理单个聚类任务

    Args:
        task_id: 任务ID
        category_topic: 类别_主题
        image_idx: 图片索引
        prompt_idx: prompt索引
        model_responses: {model_name: [response1, ...]}
        clusterer: BatchEntailmentClusterer实例

    Returns:
        结果字典
    """
    # 收集所有响应
    all_responses = []
    response_to_model = []  # 记录每个响应属于哪个模型

    for model_name in sorted(model_responses.keys()):
        responses = model_responses[model_name]
        all_responses.extend(responses)
        response_to_model.extend([model_name] * len(responses))

    n_total = len(all_responses)

    # 全局聚类
    clusters = clusterer.cluster_responses(all_responses)
    n_clusters = len(clusters)

    # 构建每个模型的分布向量
    model_distributions = {}
    for model_name in model_responses.keys():
        dist = np.zeros(n_clusters)
        for cluster_idx, cluster in enumerate(clusters):
            # 统计该模型在这个cluster中的响应数
            count = sum(
                1 for resp_idx in cluster
                if response_to_model[resp_idx] == model_name
            )
            dist[cluster_idx] = count

        # 归一化
        if dist.sum() > 0:
            dist = dist / dist.sum()

        model_distributions[model_name] = dist

    # 计算每个模型的指标
    model_metrics = {}

    for model_name in model_responses.keys():
        # 该模型的响应在各个cluster中的分布
        model_cluster_sizes = []
        for cluster in clusters:
            count = sum(
                1 for resp_idx in cluster
                if response_to_model[resp_idx] == model_name
            )
            model_cluster_sizes.append(count)

        n_model_responses = len(model_responses[model_name])

        # 计算 SE 和 Confidence
        se = compute_semantic_entropy(model_cluster_sizes, n_model_responses)
        confidence = compute_confidence(model_cluster_sizes, n_model_responses)

        # 计算 Divergence（与其他模型的平均分布比较）
        other_models = [m for m in model_responses.keys() if m != model_name]
        if other_models:
            # 计算其他模型的平均分布
            avg_other_dist = np.mean(
                [model_distributions[m] for m in other_models], axis=0
            )
            divergence = compute_js_divergence(
                model_distributions[model_name], avg_other_dist
            )
        else:
            divergence = 0.0

        # 计算 Suspicion Score
        suspicion = confidence * divergence

        model_metrics[model_name] = {
            "semantic_entropy": float(se),
            "confidence": float(confidence),
            "divergence": float(divergence),
            "suspicion_score": float(suspicion),
            "n_clusters": len([s for s in model_cluster_sizes if s > 0]),
            "cluster_sizes": model_cluster_sizes,
        }

    return {
        "task_id": task_id,
        "category_topic": category_topic,
        "image_idx": image_idx,
        "prompt_idx": prompt_idx,
        "n_total_responses": n_total,
        "n_global_clusters": n_clusters,
        "global_cluster_sizes": [len(c) for c in clusters],
        "model_metrics": model_metrics,
    }
