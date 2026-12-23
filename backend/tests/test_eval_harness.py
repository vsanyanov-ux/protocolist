"""Tests for the honest Quality Flywheel harness."""

import json
import sys
from pathlib import Path

import pytest

BACKEND_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND_DIR / "evals"))

import run_regression_evals as evals  # noqa: E402
import make_predictions  # noqa: E402


@pytest.fixture
def dataset_path():
    return str(BACKEND_DIR / "tests" / "eval" / "datasets" / "golden_protocols.json")


class TestGoldenDataset:
    def test_dataset_loads(self, dataset_path):
        dataset = evals.load_json(dataset_path)
        assert dataset["version"].startswith("2.")
        assert len(dataset["cases"]) >= 6
        for case in dataset["cases"]:
            assert case["id"]
            assert case["transcript"]
            assert case.get("expected_action_items"), case["id"]
            assert isinstance(case.get("forbidden_hallucinations", []), list)

    def test_dataset_ids_unique(self, dataset_path):
        cases = evals.load_json(dataset_path)["cases"]
        ids = [case["id"] for case in cases]
        assert len(ids) == len(set(ids))


class TestSelfTest:
    def test_self_test_passes(self):
        assert evals.self_test() is True

    def test_cli_self_test_exit_code(self):
        assert evals.main(["--self-test"]) == 0

    def test_cli_without_predictions_is_honest(self):
        # Must not claim any quality score without real model output.
        assert evals.main([]) == 2


class TestScoring:
    def test_perfect_predictions_score_100(self, dataset_path):
        dataset = evals.load_json(dataset_path)
        predictions = {}
        for case in dataset["cases"]:
            predictions[case["id"]] = {
                "case_id": case["id"],
                "protocol": "Протокол совещания",
                "decisions": [
                    {"text": decision, "grounded": True}
                    for decision in case["expected_decisions"]
                ],
                "action_items": [
                    {
                        "task": item["task"],
                        "assignee": item["assignee"],
                        "deadline_raw": item["deadline"],
                        "deadline_date": evals.parse_deadline(item["deadline"], case.get("meeting_date")),
                        "grounded": True,
                        "evidence_quote": case["transcript"][:120],
                    }
                    for item in case["expected_action_items"]
                ],
            }
        report = evals.evaluate(dataset, predictions, threshold=85.0)
        assert report["overall"] == 100.0, report["averages"]
        assert report["passed"] is True
        assert report["missing_predictions"] == []

    def test_missing_item_reduces_recall(self, dataset_path):
        dataset = evals.load_json(dataset_path)
        case = dataset["cases"][0]
        predictions = {case["id"]: {
            "case_id": case["id"],
            "protocol": "",
            "decisions": [],
            "action_items": [],  # model found nothing
        }}
        report = evals.evaluate(dataset, predictions, threshold=85.0)
        assert report["averages"]["action_items_recall"] < 100.0
        assert report["passed"] is False
        # Cases without predictions are reported, never silently passed.
        assert len(report["missing_predictions"]) == len(dataset["cases"]) - 1

    def test_hallucination_is_penalized(self, dataset_path):
        dataset = evals.load_json(dataset_path)
        case = dataset["cases"][0]
        predictions = {case["id"]: {
            "case_id": case["id"],
            "protocol": "Решили устроить массовое увольнение сотрудников.",
            "decisions": [],
            "action_items": [],
        }}
        result = evals.evaluate_case(case, predictions[case["id"]])
        assert result["scores"]["hallucination_free"] == 0.0
        assert "увольнение" in result["hallucination_hits"]

    def test_ungrounded_penalized(self):
        case = {
            "id": "c1",
            "transcript": "Петров: сделаю отчёт к пятнице.",
            "expected_action_items": [
                {"assignee": "Петров", "task": "Сделать отчёт", "deadline": "пятница"}
            ],
        }
        prediction = {
            "protocol": "",
            "decisions": [],
            "action_items": [{
                "task": "Сделать отчёт", "assignee": "Петров",
                "deadline_raw": "пятница", "grounded": False,
            }],
        }
        result = evals.evaluate_case(case, prediction)
        assert result["scores"]["action_items_recall"] == 100.0
        assert result["scores"]["grounding_rate"] == 0.0
        assert result["composite"] < 100.0

    def test_deadline_year_anchor_tolerance(self):
        case = {
            "id": "c1",
            "meeting_date": "2026-09-20",
            "transcript": "",
            "expected_action_items": [
                {"assignee": "Петров", "task": "Подготовить спецификацию", "deadline": "25.10.2026"}
            ],
        }
        wrong_year_prediction = {
            "action_items": [{
                "task": "Подготовить спецификацию", "assignee": "Петров",
                "deadline_raw": "25.10", "deadline_date": "2027-10-25", "grounded": True,
            }],
        }
        assert evals.evaluate_case(case, wrong_year_prediction)["scores"]["deadline_accuracy"] == 0.0

        exact_prediction = {
            "action_items": [{
                "task": "Подготовить спецификацию", "assignee": "Петров",
                "deadline_raw": "25.10", "deadline_date": "2026-10-25", "grounded": True,
            }],
        }
        assert evals.evaluate_case(case, exact_prediction)["scores"]["deadline_accuracy"] == 100.0

    def test_wrong_deadline_is_scored(self):
        case = {
            "id": "c1",
            "meeting_date": "2026-09-20",
            "expected_action_items": [
                {"assignee": "Петров", "task": "Подготовить спецификацию", "deadline": "25.10.2026"}
            ],
        }
        prediction = {
            "action_items": [{
                "task": "Подготовить спецификацию", "assignee": "Петров",
                "deadline_raw": "15.11.2026", "deadline_date": "2026-11-15", "grounded": True,
            }],
        }
        result = evals.evaluate_case(case, prediction)
        assert result["scores"]["deadline_accuracy"] == 0.0

    def test_assignee_is_respected(self):
        case = {
            "id": "c1",
            "expected_action_items": [
                {"assignee": "Петров", "task": "Подготовить спецификацию", "deadline": ""}
            ],
        }
        prediction = {
            "action_items": [{
                "task": "Подготовить спецификацию", "assignee": "Сидорова", "grounded": True,
            }],
        }
        result = evals.evaluate_case(case, prediction)
        assert result["scores"]["action_items_recall"] == 0.0


class TestPredictionsLoading:
    def test_rejects_bad_format(self, tmp_path):
        bad = tmp_path / "bad.json"
        bad.write_text(json.dumps({"items": []}), encoding="utf-8")
        with pytest.raises(ValueError):
            evals.load_predictions(str(bad))

    def test_cli_real_evaluation(self, dataset_path, tmp_path):
        dataset = evals.load_json(dataset_path)
        predictions = {
            "generated_at": "now",
            "predictions": [
                {
                    "case_id": case["id"],
                    "protocol": "",
                    "decisions": [],
                    "action_items": [
                        {"task": item["task"], "assignee": item["assignee"],
                         "deadline_raw": item["deadline"], "grounded": True}
                        for item in case["expected_action_items"]
                    ],
                }
                for case in dataset["cases"]
            ],
        }
        path = tmp_path / "predictions.json"
        path.write_text(json.dumps(predictions, ensure_ascii=False), encoding="utf-8")
        out = tmp_path / "report.json"
        exit_code = evals.main([
            "--dataset", dataset_path,
            "--predictions", str(path),
            "--threshold", "80",
            "--json-out", str(out),
        ])
        assert exit_code == 0
        report = json.loads(out.read_text(encoding="utf-8"))
        assert report["passed"] is True
        assert report["overall"] >= 80


class TestMakePredictions:
    def test_build_predictions(self):
        states = {
            "file-1": {
                "status": "completed",
                "protocol": "## text",
                "decisions": [{"text": "решение"}],
                "action_items": [{"task": "задача"}],
                "meeting_date": "2026-03-05",
            }
        }
        result = make_predictions.build_predictions(states, {"file-1": "case_001"})
        assert result["predictions"][0]["case_id"] == "case_001"
        assert result["predictions"][0]["protocol"] == "## text"
        assert result["skipped"] == []

    def test_missing_state_is_reported(self):
        result = make_predictions.build_predictions({}, {"file-1": "case_001"})
        assert result["predictions"] == []
        assert result["skipped"]
