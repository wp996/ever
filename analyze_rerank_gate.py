"""按粗排置信度分桶，验证重排在哪些区间真正有收益。

三个信号：
1. margin = d2 - d1（向量检索 top1 与 top2 的余弦距离差，越大越有把握）
2. agree  = 向量路 top1 与 BM25 路 top1 是否为同一块
3. 每题不重排 / 重排的 hit@1

输出：分桶表 + 覆盖率-收益曲线（决定开关阈值用）
"""
import json
import time

from langchain_community.embeddings import DashScopeEmbeddings
from langchain_core.documents import Document

import config_data as config
from hybrid_retriever import HybridRetriever, document_key
from reranker import RerankerService

EVAL_FILE = "data/eval_questions.jsonl"
CANDIDATE_K = config.rerank_candidate_k
TOP_K = 5


def load_questions():
    items = []
    with open(EVAL_FILE, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                items.append(json.loads(line))
    return items


def to_pairs(results):
    """把两种返回结构统一成 [(文本, 来源)]。
    - 不重排：[(Document, rrf_score)]
    - 重排后：[{text, metadata, ...}]
    """
    pairs = []
    for r in results:
        if isinstance(r, dict):
            pairs.append((r["text"], r["metadata"]["source"]))
        else:
            doc, _score = r
            pairs.append((doc.page_content, doc.metadata["source"]))
    return pairs


def hit_position(pairs, item):
    """首次命中的位置（从 1 开始），未命中返回 None。"""
    for pos, (text, source) in enumerate(pairs, start=1):
        if source in item["expected_sources"] and any(
            kw in text for kw in item["expected_keywords"]
        ):
            return pos
    return None


def main():
    questions = load_questions()
    print(f"评测题数：{len(questions)}")

    embedding = DashScopeEmbeddings(model=config.embedding_model_name)
    hybrid = HybridRetriever(embedding, mode="hybrid")
    reranker = RerankerService()

    # 预热，把 30s 模型加载挪到计时之外
    warm = [(Document(page_content="预热文本", metadata={"source": "warmup"}), 0.0)]
    reranker.rerank("预热", warm, top_n=1)

    rows = []
    for item in questions:
        q = item["question"]

        # 信号 1：向量路 top1 / top2 的距离间隔
        vec = hybrid._vector_search(q, 2)
        if len(vec) >= 2:
            d1, d2 = float(vec[0][1]), float(vec[1][1])
            margin = d2 - d1            # 距离越小越好，所以 d2-d1 越大越有把握
        else:
            d1 = d2 = margin = 0.0

        # 信号 2：两路 top1 是否一致
        vec_top1_key = document_key(vec[0][0]) if vec else None
        bm = hybrid._bm25_search(q, 1)
        bm_top1_key = document_key(bm[0][0]) if bm else None
        agree = (vec_top1_key is not None) and (vec_top1_key == bm_top1_key)

        # 不重排
        res_a = hybrid.search_with_scores(q, mode="hybrid", top_k=TOP_K)
        pos_a = hit_position(to_pairs(res_a), item)

        # 重排
        t0 = time.time()
        cand = hybrid.search_with_scores(q, mode="hybrid", top_k=CANDIDATE_K)
        res_b = reranker.rerank(q, cand, top_n=TOP_K)
        cost_b = time.time() - t0
        pos_b = hit_position(to_pairs(res_b), item)

        rows.append({
            "id": item["id"], "type": item["type"], "q": q,
            "d1": d1, "d2": d2, "margin": margin, "agree": agree,
            "pos_a": pos_a, "pos_b": pos_b, "cost_b": cost_b,
        })
        print(f"{item['id']} margin={margin:+.4f} agree={str(agree):<5} "
              f"不重排={pos_a if pos_a else '-':>2} 重排={pos_b if pos_b else '-':>2}")

    with open("data/rerank_gate_analysis.json", "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)

    total = len(rows)
    hit1_a = sum(1 for r in rows if r["pos_a"] == 1)
    hit1_b = sum(1 for r in rows if r["pos_b"] == 1)
    avg_cost = sum(r["cost_b"] for r in rows) / total
    print(f"\n基线   不重排 hit@1 = {hit1_a}/{total} = {hit1_a/total:.1%}")
    print(f"       重排   hit@1 = {hit1_b}/{total} = {hit1_b/total:.1%}")
    print(f"       重排平均耗时 {avg_cost:.2f}s/题")

    # ---------- 按 margin 三等分桶 ----------
    ranked = sorted(rows, key=lambda r: r["margin"])
    n = len(ranked)
    buckets = [ranked[:n // 3], ranked[n // 3: 2 * n // 3], ranked[2 * n // 3:]]
    names = ["低间隔（粗排犹豫）", "中间隔", "高间隔（粗排有把握）"]
    print("\n=== 按 margin 分桶 ===")
    print(f"{'区间':<22}{'题数':>4}{'不重排hit@1':>12}{'重排hit@1':>11}{'增益':>8}")
    for name, group in zip(names, buckets):
        ga = sum(1 for r in group if r["pos_a"] == 1)
        gb = sum(1 for r in group if r["pos_b"] == 1)
        print(f"{name:<22}{len(group):>4}{ga/len(group):>11.1%}{gb/len(group):>11.1%}"
              f"{(gb-ga)/len(group):>+8.1%}")

    # ---------- 两路一致 vs 不一致 ----------
    print("\n=== 按两路 top1 是否一致 ===")
    for flag in (True, False):
        group = [r for r in rows if r["agree"] is flag]
        if not group:
            continue
        ga = sum(1 for r in group if r["pos_a"] == 1)
        gb = sum(1 for r in group if r["pos_b"] == 1)
        label = "两路一致" if flag else "两路不一致"
        print(f"{label:<8}{len(group):>3} 题   不重排 {ga/len(group):>6.1%}   "
              f"重排 {gb/len(group):>6.1%}   增益 {(gb-ga)/len(group):+.1%}")

    # ---------- 覆盖率-收益曲线 ----------
    # 策略：margin 最小的 c% 题开重排，其余不重排
    print("\n=== 覆盖率 - 收益 - 延迟 ===")
    print(f"{'开重排比例':>10}{'题数':>6}{'整体hit@1':>11}{'vs全不重排':>12}{'估算耗时':>10}")
    base_latency = 0.18          # 不重排单题延迟（来自此前评测）
    for pct in (10, 20, 30, 40, 50, 60, 70, 80, 90, 100):
        k = max(1, round(n * pct / 100))
        gate_ids = {r["id"] for r in ranked[:k]}
        hits = sum(
            1 for r in rows
            if (r["pos_b"] == 1 if r["id"] in gate_ids else r["pos_a"] == 1)
        )
        latency = (k * (avg_cost + base_latency) + (total - k) * base_latency) / total
        print(f"{pct:>9}%{k:>6}{hits/total:>11.1%}"
              f"{(hits-hit1_a)/total:>+12.1%}{latency:>9.2f}s")


if __name__ == "__main__":
    main()
