from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

BASE_DIR = Path(__file__).resolve().parent
LABELS = ("negative", "neutral", "positive")
NO_PREDICTION = "no_valid_prediction"


def round_metric(value: float) -> float:
    return round(value, 6)


def percentile_95(values: list[float]) -> float:
    ordered = sorted(values)
    rank = max(1, math.ceil(0.95 * len(ordered)))
    return ordered[rank - 1]


def latency_metrics(results: list[dict[str, Any]]) -> dict[str, float | int | None]:
    values = [float(item["latency"]) for item in results if item.get("latency") is not None]
    if not values:
        return {"count": 0, "mean": None, "median": None, "p95": None, "min": None, "max": None}
    return {
        "count": len(values),
        "mean": round_metric(statistics.mean(values)),
        "median": round_metric(statistics.median(values)),
        "p95": round_metric(percentile_95(values)),
        "min": round_metric(min(values)),
        "max": round_metric(max(values)),
    }


def classification_metrics(
    results: list[dict[str, Any]], references: dict[int, str]
) -> dict[str, Any]:
    correct = 0
    per_class = {}
    confusion = {label: {**{predicted: 0 for predicted in LABELS}, NO_PREDICTION: 0} for label in LABELS}

    for reference_label in LABELS:
        subset = [item for item in results if references[item["id"]] == reference_label]
        tp = sum(item.get("status") == "success" and item.get("sentiment") == reference_label for item in subset)
        fp = sum(
            item.get("status") == "success"
            and item.get("sentiment") == reference_label
            and references[item["id"]] != reference_label
            for item in results
        )
        fn = len(subset) - tp
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_class[reference_label] = {
            "support": len(subset),
            "true_positive": tp,
            "false_positive": fp,
            "false_negative": fn,
            "precision": round_metric(precision),
            "recall": round_metric(recall),
            "f1": round_metric(f1),
        }

    for item in results:
        predicted = item.get("sentiment") if item.get("status") == "success" else NO_PREDICTION
        reference = references[item["id"]]
        if predicted not in LABELS:
            predicted = NO_PREDICTION
        confusion[reference][predicted] += 1
        if predicted == reference:
            correct += 1

    total = len(results)
    return {
        "exact_match_count": correct,
        "exact_match": round_metric(correct / total) if total else 0.0,
        "macro_precision": round_metric(statistics.mean(per_class[label]["precision"] for label in LABELS)),
        "macro_recall": round_metric(statistics.mean(per_class[label]["recall"] for label in LABELS)),
        "macro_f1": round_metric(statistics.mean(per_class[label]["f1"] for label in LABELS)),
        "per_class": per_class,
        "confusion_matrix": confusion,
    }


def prompt_metrics(results: list[dict[str, Any]], references: dict[int, str]) -> dict[str, Any]:
    status_counts = Counter(item.get("status", "unknown") for item in results)
    suggested = [
        item for item in results if item.get("suggested_label") in LABELS
    ]
    suggested_matches = sum(
        item.get("status") == "success" and item.get("sentiment") == item.get("suggested_label")
        for item in suggested
    )
    total = len(results)
    metrics = {
        "total": total,
        "success_count": status_counts["success"],
        "success_rate": round_metric(status_counts["success"] / total) if total else 0.0,
        "error_count": total - status_counts["success"],
        "status_counts": dict(sorted(status_counts.items())),
        "latency_seconds": latency_metrics(results),
        "sentiment_distribution": dict(
            sorted(Counter(item["sentiment"] for item in results if item.get("status") == "success").items())
        ),
        "suggested_label_agreement": {
            "matches": suggested_matches,
            "total_with_suggested_label": len(suggested),
            "rate": round_metric(suggested_matches / len(suggested)) if suggested else 0.0,
            "interpretation": "Agreement dengan label otomatis, bukan akurasi ground truth.",
        },
    }
    metrics.update(classification_metrics(results, references))
    return metrics


def agreement_metrics(results: list[dict[str, Any]], prompt_types: list[str]) -> dict[str, Any]:
    by_id: dict[int, dict[str, dict[str, Any]]] = {}
    for item in results:
        by_id.setdefault(item["id"], {})[item["prompt_type"]] = item

    pairwise = {}
    for index, left in enumerate(prompt_types):
        for right in prompt_types[index + 1 :]:
            comparable = 0
            matches = 0
            for items in by_id.values():
                left_item = items.get(left)
                right_item = items.get(right)
                if not left_item or not right_item:
                    continue
                if left_item.get("status") == right_item.get("status") == "success":
                    comparable += 1
                    matches += left_item.get("sentiment") == right_item.get("sentiment")
            pairwise[f"{left}__{right}"] = {
                "comparable_count": comparable,
                "agreement_count": matches,
                "agreement_rate": round_metric(matches / comparable) if comparable else 0.0,
            }

    complete = 0
    unanimous = 0
    disagreement_ids = []
    for comment_id, items in sorted(by_id.items()):
        if all(items.get(prompt, {}).get("status") == "success" for prompt in prompt_types):
            complete += 1
            labels = {items[prompt]["sentiment"] for prompt in prompt_types}
            if len(labels) == 1:
                unanimous += 1
            else:
                disagreement_ids.append(comment_id)
        else:
            disagreement_ids.append(comment_id)
    total_ids = len(by_id)
    return {
        "pairwise": pairwise,
        "all_prompts_successful_count": complete,
        "unanimous_count": unanimous,
        "unanimous_rate_all_ids": round_metric(unanimous / total_ids) if total_ids else 0.0,
        "unanimous_rate_complete_cases": round_metric(unanimous / complete) if complete else 0.0,
        "disagreement_or_error_ids": disagreement_ids,
    }


def load_reference(path: Path) -> dict[int, str]:
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    references = {}
    for row in rows:
        comment_id = int(row["id"])
        label = row["reference_label"].strip().lower()
        if comment_id in references:
            raise ValueError(f"Label referensi duplikat untuk id={comment_id}.")
        if label not in LABELS:
            raise ValueError(f"Label referensi tidak valid untuk id={comment_id}: {label}")
        references[comment_id] = label
    return references


def normalize_result(item: dict[str, Any]) -> dict[str, Any]:
    normalized = dict(item)
    normalized["latency"] = item.get("latency_sec")
    normalized["runner_status"] = item.get("status")
    raw = item.get("response")
    parsed = None
    parse_error = None
    try:
        if not isinstance(raw, str) or not raw.strip():
            raise ValueError("Respons kosong.")
        parsed = json.loads(raw)
    except (json.JSONDecodeError, ValueError) as exc:
        parse_error = exc

    if parse_error is not None:
        normalized["status"] = "invalid_json" if isinstance(raw, str) and raw.strip() else "inference_error"
        normalized["error"] = item.get("error") or str(parse_error)
        return normalized
    if not isinstance(parsed, dict):
        normalized["status"] = "invalid_schema"
        normalized["error"] = item.get("error") or "Respons JSON bukan objek."
        return normalized

    sentiment = str(parsed.get("sentiment", "")).strip().lower()
    reason = parsed.get("reason")
    normalized["sentiment"] = sentiment
    normalized["reason"] = reason if isinstance(reason, str) else ""
    if sentiment not in LABELS:
        normalized["status"] = "invalid_label"
        normalized["error"] = item.get("error") or f"Label tidak valid: {sentiment!r}"
    elif not isinstance(reason, str) or not reason.strip():
        normalized["status"] = "invalid_schema"
        normalized["error"] = "Field reason harus berupa string yang tidak kosong."
    elif item.get("status") == "ok":
        normalized["status"] = "success"
        normalized["error"] = None
    else:
        normalized["status"] = "invalid_schema"
        normalized["error"] = item.get("error") or "Status runner tidak sesuai dengan isi respons."
    return normalized


def validate_results(payload: dict[str, Any], allow_partial: bool) -> list[dict[str, Any]]:
    metadata = payload.get("metadata", {})
    results = payload.get("results")
    if not isinstance(results, list) or not results:
        raise ValueError("File input tidak memiliki array results yang terisi.")
    prompt_types = metadata.get("prompt_types", [])
    expected_count = metadata.get("num_comments", 0) * len(prompt_types)
    if not allow_partial and len(results) != expected_count:
        raise ValueError("Eksperimen belum lengkap. Gunakan --allow-partial hanya untuk memeriksa smoke test.")
    if len(results) != metadata.get("total_records"):
        raise ValueError("Jumlah record tidak konsisten dengan metadata runner.")

    keys = [(item.get("id"), item.get("prompt_type")) for item in results]
    if len(keys) != len(set(keys)):
        raise ValueError("Terdapat kombinasi id dan prompt_type duplikat.")
    required = {"id", "query", "response", "latency_sec", "prompt_type", "status"}
    for item in results:
        missing = required - item.keys()
        if missing:
            raise ValueError(f"Record kehilangan field wajib runner: {sorted(missing)}")
        if item.get("latency_sec") is not None and not isinstance(item["latency_sec"], (int, float)):
            raise ValueError("Field latency_sec harus berupa angka atau null.")
    return [normalize_result(item) for item in results]


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluasi hasil eksperimen tiga prompt.")
    parser.add_argument("--input", default="results/output.json")
    parser.add_argument("--reference", default="evaluation/reference_labels.csv")
    parser.add_argument("--output-dir", default="results")
    parser.add_argument("--allow-partial", action="store_true")
    args = parser.parse_args()

    input_path = Path(args.input)
    output_dir = Path(args.output_dir)
    payload = json.loads(input_path.read_text(encoding="utf-8"))
    results = validate_results(payload, args.allow_partial)
    references = load_reference(Path(args.reference))
    result_ids = {item["id"] for item in results}
    if not result_ids.issubset(references.keys()):
        raise ValueError(f"Label referensi tidak tersedia untuk id: {sorted(result_ids - references.keys())}")

    prompt_types = list(payload["metadata"]["prompt_types"])
    prompts = {
        prompt: prompt_metrics([item for item in results if item["prompt_type"] == prompt], references)
        for prompt in prompt_types
    }
    ranking = sorted(
        prompt_types,
        key=lambda prompt: (
            -prompts[prompt]["exact_match"],
            -prompts[prompt]["macro_f1"],
            prompts[prompt]["error_count"],
            prompts[prompt]["latency_seconds"]["median"] or math.inf,
        ),
    )
    summary = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "source": str(input_path),
        "experiment": payload["metadata"],
        "evaluation_scope": {
            "record_count": len(results),
            "comment_count": len(result_ids),
            "prompt_types": prompt_types,
            "runner_branch": "origin/feat/run-experiment",
            "latency_source_field": "latency_sec",
            "reference_file": str(args.reference),
            "reference_caveat": (
                "Label referensi adalah anotasi awal berbantuan AI dan belum diverifikasi manusia; "
                "metrik terhadap referensi bukan akurasi final. suggested_label hanya dipakai untuk agreement."
            ),
        },
        "prompts": prompts,
        "inter_prompt_agreement": agreement_metrics(results, prompt_types),
        "overall_latency_seconds": latency_metrics(results),
        "ranking_note": "Peringkat mengutamakan exact_match, lalu macro_f1, sedikit error, dan median latency.",
        "ranking": ranking,
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    columns = [
        "id", "query", "prompt_type", "sentiment", "reason", "latency", "status", "error",
        "reference_label", "is_correct", "suggested_label", "matches_suggested_label",
    ]
    with (output_dir / "evaluation.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for item in results:
            is_success = item.get("status") == "success"
            writer.writerow({
                "id": item["id"],
                "query": item["query"],
                "prompt_type": item["prompt_type"],
                "sentiment": item.get("sentiment"),
                "reason": item.get("reason"),
                "latency": item.get("latency"),
                "status": item.get("status"),
                "error": item.get("error"),
                "reference_label": references[item["id"]],
                "is_correct": is_success and item.get("sentiment") == references[item["id"]],
                "suggested_label": item.get("suggested_label"),
                "matches_suggested_label": is_success and item.get("sentiment") == item.get("suggested_label"),
            })

    for prompt in prompt_types:
        metrics = prompts[prompt]
        latency = metrics["latency_seconds"]
        print(
            f"{prompt}: exact_match={metrics['exact_match']:.2%}, "
            f"macro_f1={metrics['macro_f1']:.2%}, success={metrics['success_rate']:.2%}, "
            f"median_latency={latency['median']}s"
        )
    print(f"Evaluasi tersimpan di {output_dir / 'summary.json'} dan {output_dir / 'evaluation.csv'}")


if __name__ == "__main__":
    main()
