import json
import os
from collections import defaultdict


def generate_error_analysis(features, cfg, output_path):
    role_stats = defaultdict(lambda: {"TP": 0, "FP": 0, "FN": 0, "TN": 0})
    global_stats = {"TP": 0, "FP": 0, "FN": 0, "TN": 0, "total_roles": 0}

    for feature in features:
        for role in feature.arg_list:
            gt_list = feature.gt_dict_word.get(role, [])
            pred_list = list(set(feature.pred_dict_word.get(role, [])))

            gt_list = [span for span in gt_list if span != (-1, -1) and span != (0, 0)]
            pred_list = [span for span in pred_list if span != (-1, -1) and span != (0, 0)]

            gold_exist = len(gt_list) > 0
            pred_exist = len(pred_list) > 0

            if gold_exist and pred_exist:
                status = "TP"
            elif not gold_exist and not pred_exist:
                status = "TN"
            elif not gold_exist and pred_exist:
                status = "FP"
            else:
                status = "FN"

            role_stats[role][status] += 1
            global_stats[status] += 1
            global_stats["total_roles"] += 1

    top_over_extracted = sorted(role_stats.items(), key=lambda x: x[1]["FP"], reverse=True)[:10]
    top_under_extracted = sorted(role_stats.items(), key=lambda x: x[1]["FN"], reverse=True)[:10]

    tp = global_stats["TP"]
    fp = global_stats["FP"]
    fn = global_stats["FN"]
    tn = global_stats["TN"]
    total = global_stats["total_roles"]

    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-9)
    accuracy = (tp + tn) / max(total, 1)

    num_pos = tp + fn
    num_neg = tn + fp
    pos_ratio = num_pos / max(total, 1)

    report = {
        "metadata": {
            "dataset_type": getattr(cfg, "dataset_type", "unknown"),
            "role_presence_threshold": getattr(cfg, "role_presence_threshold", -1.0),
            "decode_round": getattr(cfg, "decode_round", "last"),
            "logic_epsilon": getattr(cfg, "logic_epsilon", 1e-4),
            "npmi_threshold": getattr(cfg, "npmi_threshold", 0.1),
        },
        "global_metrics": {
            "Role_Existence_F1": f1,
            "Role_Existence_Precision": precision,
            "Role_Existence_Recall": recall,
            "Role_Existence_Accuracy": accuracy,
            "Counts": global_stats,
        },
        "imbalance_analysis": {
            "num_positive_roles": num_pos,
            "num_negative_roles": num_neg,
            "positive_ratio": pos_ratio,
        },
        "role_wise_top10_over_extracted_FP": [
            {"role": k, "FP": v["FP"], "TP": v["TP"], "FN": v["FN"], "TN": v["TN"]}
            for k, v in top_over_extracted
        ],
        "role_wise_top10_under_extracted_FN": [
            {"role": k, "FN": v["FN"], "TP": v["TP"], "FP": v["FP"], "TN": v["TN"]}
            for k, v in top_under_extracted
        ],
        "per_role_stats": role_stats,
    }

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=4, ensure_ascii=False)
