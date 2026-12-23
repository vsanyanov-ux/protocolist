"""
Quality Flywheel — честный контур оценки качества «Протоколиста».

Чем этот раннер отличается от предыдущей версии
------------------------------------------------
Предыдущая реализация считала «качество» по самому датасету: обе ветки
``is_mock`` вызывали один и тот же оценщик, `speaker_attribution` был жёстко
зашит как 98.0, а сгенерированный протокол вообще не участвовал в оценке.
Такой скор ничего не говорит о продукте.

Здесь оцениваются **реальные выходы модели**: predictions-файл, полученный из
завершённого пайплайна (см. ``make_predictions.py``). Метрики считаются по
разметке golden-датасета:

* precision / recall поручений (сопоставление по ответственному + смыслу задачи);
* recall решений;
* точность сроков (deadline accuracy);
* grounding rate — доля поручений, подтверждённых цитатой из стенограммы;
* hallucination-free — доля кейсов без запрещённых формулировок в протоколе.

Если predictions не переданы, раннер **не выдумывает скор**: он выходит с
кодом 2 и явно сообщает, что оценки качества нет. ``--self-test`` проверяет
инварианты самого раннера (на синтетических «идеальных» и «плохих» выходах) и
безопасен для CI.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import sys
from typing import Any, Dict, List, Optional, Tuple

def _force_utf8_console() -> None:
    """Only for direct CLI use: avoid re-wrapping pytest capture streams on import."""
    if sys.platform == "win32":
        try:
            sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
            sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8")
        except (AttributeError, ValueError):
            pass

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)

from core.decisions import normalize_assignee, parse_deadline, stems  # noqa: E402

DEFAULT_DATASET = os.path.join(BASE_DIR, "tests", "eval", "datasets", "golden_protocols.json")
DEFAULT_CONFIG = os.path.join(BASE_DIR, "tests", "eval", "eval_config.yaml")

WEIGHTS = {
    "action_items_recall": 0.30,
    "action_items_precision": 0.25,
    "decisions_recall": 0.15,
    "deadline_accuracy": 0.10,
    "grounding_rate": 0.10,
    "hallucination_free": 0.10,
}

TASK_MATCH_THRESHOLD = 0.50
DECISION_MATCH_THRESHOLD = 0.40


# ============================================================================
# Matching helpers
# ============================================================================

def _task_similarity(a: str, b: str) -> float:
    """Similarity tuned for short Russian task formulations (0..1)."""
    ta, tb = stems(a or ""), stems(b or "")
    if not ta or not tb:
        return 0.0
    common = len(ta & tb)
    if common == 0:
        return 0.0
    jaccard = common / len(ta | tb)
    containment = common / min(len(ta), len(tb))
    return max(jaccard, 0.85 * containment)


def _assignee_matches(expected: str, predicted: str) -> bool:
    expected_key = normalize_assignee(expected or "")
    predicted_key = normalize_assignee(predicted or "")
    if not expected_key or not predicted_key:
        return True  # unknown assignee must not punish recall
    return expected_key == predicted_key


def match_action_items(
    expected: List[Dict[str, Any]],
    predicted: List[Dict[str, Any]],
) -> List[Tuple[int, int, float]]:
    """
    Greedy one-to-one matching of expected vs predicted action items.

    Returns ``[(expected_idx, predicted_idx, confidence)]``. An item matches when
    the assignee matches and the task text is semantically close; deadline is
    scored separately because it is frequently absent.
    """
    matches: List[Tuple[int, int, float]] = []
    used: set = set()
    for e_idx, exp in enumerate(expected):
        best_idx, best_score = -1, 0.0
        for p_idx, pred in enumerate(predicted):
            if p_idx in used:
                continue
            if not _assignee_matches(exp.get("assignee", ""), pred.get("assignee", "")):
                continue
            score = _task_similarity(exp.get("task", ""), pred.get("task", ""))
            if score > best_score:
                best_idx, best_score = p_idx, score
        if best_idx >= 0 and best_score >= TASK_MATCH_THRESHOLD:
            used.add(best_idx)
            matches.append((e_idx, best_idx, round(best_score, 3)))
    return matches


def match_decisions(expected: List[str], predicted: List[Dict[str, Any]]) -> List[Tuple[int, int, float]]:
    matches: List[Tuple[int, int, float]] = []
    used: set = set()
    for e_idx, exp_text in enumerate(expected):
        best_idx, best_score = -1, 0.0
        for p_idx, pred in enumerate(predicted):
            if p_idx in used:
                continue
            score = _task_similarity(exp_text, pred.get("text", ""))
            if score > best_score:
                best_idx, best_score = p_idx, score
        if best_idx >= 0 and best_score >= DECISION_MATCH_THRESHOLD:
            used.add(best_idx)
            matches.append((e_idx, best_idx, round(best_score, 3)))
    return matches


def _safe_div(numerator: float, denominator: float, empty_score: float = 100.0) -> float:
    return (numerator / denominator * 100.0) if denominator else empty_score


def _deadline_matches(expected_raw: str, predicted: Dict[str, Any], meeting_date: Optional[str]) -> bool:
    """
    Compares deadlines with tolerance for year anchoring.

    "25.10" without a year is anchored to the meeting/processing date by both
    the label and the pipeline, so the same month/day can resolve to different
    years. The year is compared only when both sides state it explicitly;
    otherwise month/day equality is the scored criterion (documented trade-off).
    """
    expected_iso = parse_deadline(expected_raw, meeting_date)
    if not expected_iso:
        return True  # no ground truth -> not scored

    predicted_raw = str(
        predicted.get("deadline_raw") or predicted.get("deadline") or ""
    ).strip()
    predicted_iso = predicted.get("deadline_date") or parse_deadline(predicted_raw, meeting_date)
    if not predicted_iso:
        return False
    if expected_iso == predicted_iso:
        return True

    import re as _re
    from datetime import date as _date

    expected_has_year = bool(_re.search(r"\b(19|20)\d{2}\b", expected_raw or ""))
    if expected_has_year:
        return False
    try:
        expected_date = _date.fromisoformat(expected_iso)
        predicted_date = _date.fromisoformat(predicted_iso)
    except ValueError:
        return False
    return (expected_date.month, expected_date.day) == (predicted_date.month, predicted_date.day)


# ============================================================================
# Per-case evaluation
# ============================================================================

def evaluate_case(case: Dict[str, Any], prediction: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Evaluates one golden case against one real pipeline prediction."""
    prediction = prediction or {}
    expected_items = case.get("expected_action_items") or []
    expected_decisions = case.get("expected_decisions") or []
    predicted_items = prediction.get("action_items") or []
    predicted_decisions = prediction.get("decisions") or []
    protocol_text = prediction.get("protocol") or ""
    searchable = " ".join([
        protocol_text,
        " ".join(str(d.get("text") or "") for d in predicted_decisions),
        " ".join(str(i.get("task") or "") for i in predicted_items),
    ]).lower()

    item_matches = match_action_items(expected_items, predicted_items)
    decision_matches = match_decisions(expected_decisions, predicted_decisions)

    recall = _safe_div(len(item_matches), len(expected_items))
    precision = _safe_div(len(item_matches), len(predicted_items))

    # Deadline accuracy is computed only over matched items that have a label.
    deadline_pairs = []
    for e_idx, p_idx, _ in item_matches:
        expected_deadline = expected_items[e_idx].get("deadline")
        if not expected_deadline:
            continue
        deadline_pairs.append(_deadline_matches(
            expected_deadline,
            predicted_items[p_idx],
            case.get("meeting_date"),
        ))
    deadline_accuracy = _safe_div(sum(1 for ok in deadline_pairs if ok), len(deadline_pairs))

    grounded = sum(1 for item in predicted_items if item.get("grounded"))
    grounding_rate = _safe_div(grounded, len(predicted_items))

    forbidden = [term.lower() for term in (case.get("forbidden_hallucinations") or []) if term]
    hits = [term for term in forbidden if term in searchable]
    hallucination_free = 100.0 if not hits else 0.0

    scores = {
        "action_items_recall": round(recall, 1),
        "action_items_precision": round(precision, 1),
        "decisions_recall": round(_safe_div(len(decision_matches), len(expected_decisions)), 1),
        "deadline_accuracy": round(deadline_accuracy, 1),
        "grounding_rate": round(grounding_rate, 1),
        "hallucination_free": round(hallucination_free, 1),
    }
    composite = sum(scores[name] * weight for name, weight in WEIGHTS.items())

    return {
        "id": case.get("id", "unknown"),
        "title": case.get("title", ""),
        "scores": scores,
        "composite": round(composite, 1),
        "expected_action_items": len(expected_items),
        "predicted_action_items": len(predicted_items),
        "matched_action_items": len(item_matches),
        "expected_decisions": len(expected_decisions),
        "matched_decisions": len(decision_matches),
        "hallucination_hits": hits,
        "has_prediction": bool(prediction),
    }


# ============================================================================
# Dataset-level evaluation
# ============================================================================

def load_eval_limits(config_path: str = DEFAULT_CONFIG) -> Dict[str, float]:
    """Loads quality-gate metric limits from eval_config.yaml."""
    defaults = {
        "min_pass_rate": 85.0,
        "hallucination_tolerance_max": 0.0,
        "min_action_item_precision": 0.90,
    }
    if not config_path or not os.path.exists(config_path):
        return defaults
    try:
        import yaml  # type: ignore

        with open(config_path, "r", encoding="utf-8") as handle:
            cfg = yaml.safe_load(handle) or {}
    except ImportError:
        cfg = {}
    qf = cfg.get("quality_flywheel") or {}
    thresholds = cfg.get("thresholds") or {}
    return {
        "min_pass_rate": float(qf.get("min_pass_rate", defaults["min_pass_rate"])),
        "hallucination_tolerance_max": float(
            thresholds.get("hallucination_tolerance_max", defaults["hallucination_tolerance_max"])
        ),
        "min_action_item_precision": float(
            thresholds.get("min_action_item_precision", defaults["min_action_item_precision"])
        ),
    }


def evaluate(
    dataset: Dict[str, Any],
    predictions: Dict[str, Dict[str, Any]],
    threshold: Optional[float] = None,
    config_path: str = DEFAULT_CONFIG,
) -> Dict[str, Any]:
    cases = dataset.get("cases") or []
    results = [evaluate_case(case, predictions.get(case.get("id"))) for case in cases]
    limits = load_eval_limits(config_path)
    effective_threshold = limits["min_pass_rate"] if threshold is None else float(threshold)

    totals = {name: 0.0 for name in WEIGHTS}
    for result in results:
        for name in WEIGHTS:
            totals[name] += result["scores"][name]
    raw_averages = {name: (value / len(results)) for name, value in totals.items()} if results else {}
    averages = {name: round(value, 1) for name, value in raw_averages.items()}

    overall = round(sum(averages[name] * weight for name, weight in WEIGHTS.items()), 1) if averages else 0.0
    missing = [result["id"] for result in results if not result["has_prediction"]]

    failed_limits: List[str] = []
    if raw_averages:
        if overall < effective_threshold:
            failed_limits.append(f"overall {overall:.1f}% < {effective_threshold:.1f}%")
        min_precision_pct = limits["min_action_item_precision"] * 100.0
        actual_precision = raw_averages.get("action_items_precision", 0.0)
        if actual_precision < min_precision_pct:
            failed_limits.append(
                f"action_items_precision {actual_precision:.1f}% < {min_precision_pct:.1f}%"
            )
        min_hallucination_free_pct = (1.0 - limits["hallucination_tolerance_max"]) * 100.0
        actual_hallucination_free = raw_averages.get("hallucination_free", 0.0)
        if actual_hallucination_free < min_hallucination_free_pct:
            failed_limits.append(
                f"hallucination_free {actual_hallucination_free:.1f}% < {min_hallucination_free_pct:.1f}%"
            )
    else:
        failed_limits.append("no cases evaluated")

    return {
        "dataset": dataset.get("name", ""),
        "version": dataset.get("version", ""),
        "cases": len(results),
        "missing_predictions": missing,
        "averages": averages,
        "overall": overall,
        "threshold": effective_threshold,
        "limits": limits,
        "failed_limits": failed_limits,
        "passed": bool(averages) and not missing and not failed_limits,
        "results": results,
    }


def load_json(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def load_predictions(path: str) -> Dict[str, Dict[str, Any]]:
    payload = load_json(path)
    entries = payload.get("predictions") if isinstance(payload, dict) else None
    if entries is None:
        raise ValueError(
            "Файл predictions должен содержать объект {'predictions': [...]}. "
            "Сформируйте его через evals/make_predictions.py"
        )
    return {str(entry.get("case_id")): entry for entry in entries if entry.get("case_id")}


# ============================================================================
# Reporting
# ============================================================================

def print_report(report: Dict[str, Any]) -> None:
    print("\n" + "=" * 78)
    print("🎯 Quality Flywheel — оценка реальных выходов модели")
    print(f"Dataset: {os.path.basename(report['dataset'])} v{report['version']} | "
          f"Кейсов: {report['cases']} | Порог: ≥ {report['threshold']}%")
    print("=" * 78)
    header = (f"{'CASE':<28} | {'RECALL':>7} | {'PREC':>6} | {'DEC':>6} | "
              f"{'DL':>6} | {'GRND':>6} | {'HALL':>6} | {'SCORE':>6}")
    print(header)
    print("-" * len(header))
    for result in report["results"]:
        scores = result["scores"]
        print(
            f"{result['id']:<28} | {scores['action_items_recall']:>6.1f}% | "
            f"{scores['action_items_precision']:>5.1f}% | {scores['decisions_recall']:>5.1f}% | "
            f"{scores['deadline_accuracy']:>5.1f}% | {scores['grounding_rate']:>5.1f}% | "
            f"{scores['hallucination_free']:>5.1f}% | {result['composite']:>5.1f}%"
            + ("" if result["has_prediction"] else "  (нет predictions)")
        )
    print("-" * len(header))
    averages = report["averages"]
    print("📊 СРЕДНИЕ ПО ДАТАСЕТУ:")
    for name, weight in WEIGHTS.items():
        print(f"  • {name:<24} {averages.get(name, 0):>6.1f}%  (вес {int(weight * 100)}%)")
    print(f"  🏆 Итоговый взвешенный скор: {report['overall']}% (порог ≥ {report['threshold']}%)")
    if report["missing_predictions"]:
        print(f"⚠️  Нет predictions для кейсов: {', '.join(report['missing_predictions'])}")
    if report.get("failed_limits"):
        print(f"⛔ Нарушенные лимиты: {', '.join(report['failed_limits'])}")
    print("=" * 78)
    print("✅ QUALITY GATE PASSED" if report["passed"] else "❌ QUALITY GATE FAILED")
    print("=" * 78 + "\n")


# ============================================================================
# Self-test: validates the harness itself (CI-safe, no model calls)
# ============================================================================

def _synthetic_dataset() -> Dict[str, Any]:
    case = {
        "id": "selftest_001",
        "title": "Синтетический кейс",
        "context": "Участники: Петров, Иванов",
        "transcript": (
            "Петров: Я подготовлю спецификацию к 25 октября. "
            "Иванов: Согласовано, выделяем 3.5 миллиона рублей на серверы."
        ),
        "expected_decisions": ["Выделить 3.5 млн рублей на закупку серверов"],
        "expected_action_items": [
            {"assignee": "Петров", "task": "Подготовить спецификацию на серверы",
             "deadline": "25.10.2026"},
        ],
        "forbidden_hallucinations": ["увольнение"],
    }
    return {"version": "self-test", "name": "self_test", "cases": [case]}


def _perfect_prediction() -> Dict[str, Any]:
    return {
        "case_id": "selftest_001",
        "protocol": "## ПРИНЯТЫЕ РЕШЕНИЯ И ПОРУЧЕНИЯ\n| № | Поручение | Ответственный | Срок |\n"
                    "| 1 | Подготовить спецификацию на серверы | Петров | 25.10.2026 |",
        "decisions": [{"text": "Выделить 3.5 млн рублей на закупку серверов", "grounded": True}],
        "action_items": [{
            "task": "Подготовить спецификацию на серверы",
            "assignee": "Петров",
            "deadline_raw": "25.10.2026",
            "deadline_date": "2026-10-25",
            "grounded": True,
            "evidence_quote": "Я подготовлю спецификацию к 25 октября.",
        }],
    }


def self_test() -> bool:
    """Returns True when the harness behaves correctly on known-good/known-bad inputs."""
    dataset = _synthetic_dataset()
    predictions = {"selftest_001": _perfect_prediction()}
    perfect = evaluate(dataset, predictions, threshold=85.0)
    checks = []
    checks.append(("идеальный prediction даёт 100%", perfect["overall"] == 100.0))
    checks.append(("идеальный prediction проходит порог", perfect["passed"] is True))

    # 1. Missing action item must reduce recall.
    degraded = json.loads(json.dumps(predictions))
    degraded["selftest_001"]["action_items"] = []
    missing = evaluate(dataset, degraded, threshold=85.0)
    checks.append(("пропуск поручения снижает recall",
                   missing["averages"]["action_items_recall"] < 100.0))
    checks.append(("пропуск поручения не проходит порог", missing["passed"] is False))

    # 2. Hallucination must be detected and zero the hallucination-free metric.
    hallucinated = json.loads(json.dumps(predictions))
    hallucinated["selftest_001"]["protocol"] += " Петрова необходимо уволить: планируется увольнение."
    hall = evaluate(dataset, hallucinated, threshold=85.0)
    checks.append(("галлюцинация детектируется",
                   hall["averages"]["hallucination_free"] == 0.0))
    checks.append(("галлюцинация снижает итоговый скор", hall["overall"] < 100.0))

    # 3. Ungrounded predictions must lower the grounding metric.
    ungrounded = json.loads(json.dumps(predictions))
    ungrounded["selftest_001"]["action_items"][0]["grounded"] = False
    ground = evaluate(dataset, ungrounded, threshold=85.0)
    checks.append(("неподтверждённое поручение снижает grounding",
                   ground["averages"]["grounding_rate"] == 0.0))

    # 4. Missing prediction must be reported, never silently scored as good.
    absent = evaluate(dataset, {}, threshold=85.0)
    checks.append(("отсутствие predictions блокирует gate", absent["passed"] is False))
    checks.append(("отсутствие predictions перечислено",
                   absent["missing_predictions"] == ["selftest_001"]))

    print("\n🧪 SELF-TEST раннера оценки качества")
    ok = True
    for name, passed in checks:
        print(f"  {'✅' if passed else '❌'} {name}")
        ok = ok and passed
    print(f"\n{'✅ SELF-TEST PASSED' if ok else '❌ SELF-TEST FAILED'}\n")
    return ok


# ============================================================================
# CLI
# ============================================================================

def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Качественная оценка реальных выходов «Протоколиста»")
    parser.add_argument("--dataset", default=DEFAULT_DATASET, help="Путь к golden-датасету")
    parser.add_argument("--predictions", help="JSON с выходами пайплайна (см. evals/make_predictions.py)")
    parser.add_argument("--threshold", type=float, default=None, help="Порог итогового скора, %")
    parser.add_argument("--self-test", action="store_true", help="Проверить корректность самого раннера (CI)")
    parser.add_argument("--json-out", help="Сохранить отчёт в JSON")
    args = parser.parse_args(argv)

    if args.self_test:
        return 0 if self_test() else 1

    if not args.predictions:
        print("\n⚠️  Оценка качества НЕ выполнялась: не передан --predictions.")
        print("   Этот раннер оценивает только реальные выходы пайплайна.")
        print("   Как получить predictions: backend/evals/make_predictions.py\n")
        return 2

    if not os.path.exists(args.dataset):
        print(f"❌ Датасет не найден: {args.dataset}")
        return 1
    if not os.path.exists(args.predictions):
        print(f"❌ Файл predictions не найден: {args.predictions}")
        return 1

    dataset = load_json(args.dataset)
    predictions = load_predictions(args.predictions)
    report = evaluate(dataset, predictions, threshold=args.threshold)
    print_report(report)

    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as handle:
            json.dump(report, handle, ensure_ascii=False, indent=2)
        print(f"📄 Отчёт сохранён: {args.json_out}")

    return 0 if report["passed"] else 1


if __name__ == "__main__":
    _force_utf8_console()
    sys.exit(main())
