"""
NER 评估指标：精确率、召回率、F1（严格匹配 + 宽松匹配）
适用于 CLUENER2020 (10 种实体类型)
"""
class NERMetrics:
    def __init__(self, entity_types=None):
        self.entity_types = entity_types or [
            "address", "book", "company", "game", "government",
            "movie", "name", "organization", "position", "scene",
        ]
        self.reset()

    def reset(self):
        self.strict_tp = self.strict_fp = self.strict_fn = 0
        self.relaxed_tp = self.relaxed_fp = self.relaxed_fn = 0
        self.type_metrics = {t: {"tp": 0, "fp": 0, "fn": 0} for t in self.entity_types}

    @staticmethod
    def span_overlap(span1, span2):
        start = max(span1[0], span2[0])
        end = min(span1[1], span2[1])
        return max(0, end - start + 1)

    @staticmethod
    def relaxed_match(pred_span, pred_type, gold_span, gold_type):
        if pred_type != gold_type:
            return False
        overlap = NERMetrics.span_overlap(pred_span, gold_span)
        if overlap == 0:
            return False
        pred_len = pred_span[1] - pred_span[0] + 1
        gold_len = gold_span[1] - gold_span[0] + 1
        union = pred_len + gold_len - overlap
        iou = overlap / union if union > 0 else 0
        return iou > 0.5

    def update(self, pred_spans, gold_spans):
        pred_set = set(pred_spans)
        gold_set = set(gold_spans)
        strict_correct = pred_set & gold_set
        self.strict_tp += len(strict_correct)
        self.strict_fp += len(pred_set - gold_set)
        self.strict_fn += len(gold_set - pred_set)
        pred_used = [False] * len(pred_spans)
        gold_used = [False] * len(gold_spans)
        for i, p in enumerate(pred_spans):
            for j, g in enumerate(gold_spans):
                if not pred_used[i] and not gold_used[j] and p == g:
                    self.relaxed_tp += 1
                    pred_used[i] = gold_used[j] = True
        for i, p in enumerate(pred_spans):
            if pred_used[i]:
                continue
            for j, g in enumerate(gold_spans):
                if not gold_used[j] and self.relaxed_match((p[0], p[1]), p[2], (g[0], g[1]), g[2]):
                    self.relaxed_tp += 1
                    pred_used[i] = True
                    gold_used[j] = True
                    break
        self.relaxed_fp += sum(1 for u in pred_used if not u)
        self.relaxed_fn += sum(1 for u in gold_used if not u)
        for p in pred_spans:
            etype = p[2]
            if etype in self.type_metrics:
                if p in gold_set:
                    self.type_metrics[etype]["tp"] += 1
                else:
                    self.type_metrics[etype]["fp"] += 1
        for g in gold_spans:
            etype = g[2]
            if etype in self.type_metrics and g not in pred_set:
                self.type_metrics[etype]["fn"] += 1

    def compute_f1(self, tp, fp, fn):
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        return precision, recall, f1

    def get_results(self):
        results = {}
        p, r, f = self.compute_f1(self.strict_tp, self.strict_fp, self.strict_fn)
        results["strict"] = {"precision": p, "recall": r, "f1": f}
        p, r, f = self.compute_f1(self.relaxed_tp, self.relaxed_fp, self.relaxed_fn)
        results["relaxed"] = {"precision": p, "recall": r, "f1": f}
        results["per_type"] = {}
        for etype, counts in self.type_metrics.items():
            p, r, f = self.compute_f1(counts["tp"], counts["fp"], counts["fn"])
            results["per_type"][etype] = {"precision": p, "recall": r, "f1": f}
        return results

    def print_results(self):
        results = self.get_results()
        print("=" * 60)
        print("NER 评估结果 (CLUENER2020)")
        print("=" * 60)
        s = results["strict"]
        print(f"\n严格匹配: P={s['precision']:.4f} R={s['recall']:.4f} F1={s['f1']:.4f}")
        r = results["relaxed"]
        print(f"宽松匹配: P={r['precision']:.4f} R={r['recall']:.4f} F1={r['f1']:.4f}")
        print("\n按实体类型 (严格):")
        for etype, m in results["per_type"].items():
            print(f"  {etype:15s}: P={m['precision']:.4f} R={m['recall']:.4f} F1={m['f1']:.4f}")
        print("=" * 60)
