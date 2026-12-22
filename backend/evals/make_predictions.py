"""
Собирает predictions для Quality Flywheel из **реальных** прогонов пайплайна.

Источник — состояние задачи, которое «Протоколист» уже сохраняет в
``storage/status.db`` (тот же JSON отдаёт ``GET /state/{file_id}``). После
появления реестра в состоянии есть ``protocol``, ``decisions`` и
``action_items``, поэтому оценка качества больше не требует ручной сборки.

Пример работы:

1. Прогнать совещания из golden-датасета через обычный ``POST /process-meeting``.
2. Записать соответствие «file_id -> case_id датасета» в JSON:
   ``{"<file_id>": "case_001_finance_budget"}``
3. Собрать predictions и запустить оценку:

   python evals/make_predictions.py --db storage/status.db --case-map evals/case_map.json \\
       --out evals/predictions.json
   python evals/run_regression_evals.py --predictions evals/predictions.json --threshold 85
"""

from __future__ import annotations

import argparse
import io
import json
import os
import sqlite3
import sys
from datetime import datetime
from typing import Any, Dict, List, Optional

def _force_utf8_console() -> None:
    """Only for direct CLI use: avoid re-wrapping pytest capture streams on import."""
    if sys.platform == "win32":
        try:
            sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
            sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8")
        except (AttributeError, ValueError):
            pass

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_DB = os.path.join(BASE_DIR, "storage", "status.db")


def load_state_from_db(db_path: str) -> Dict[str, Dict[str, Any]]:
    """Reads every persisted MeetingState from the status database."""
    if not os.path.exists(db_path):
        raise FileNotFoundError(f"База статусов не найдена: {db_path}")
    states: Dict[str, Dict[str, Any]] = {}
    with sqlite3.connect(db_path) as conn:
        rows = conn.execute("SELECT file_id, data FROM tasks").fetchall()
    for file_id, raw in rows:
        try:
            data = json.loads(raw) if isinstance(raw, str) else raw
        except (json.JSONDecodeError, TypeError):
            continue
        if data.get("status") != "completed":
            continue
        states[file_id] = data
    return states


def load_state_from_files(paths: List[str]) -> Dict[str, Dict[str, Any]]:
    states: Dict[str, Dict[str, Any]] = {}
    for path in paths:
        with open(path, "r", encoding="utf-8") as handle:
            data = json.load(handle)
        file_id = data.get("file_id") or os.path.splitext(os.path.basename(path))[0]
        states[file_id] = data
    return states


def build_predictions(
    states: Dict[str, Dict[str, Any]],
    case_map: Dict[str, str],
) -> Dict[str, Any]:
    predictions: List[Dict[str, Any]] = []
    skipped: List[str] = []
    for file_id, case_id in case_map.items():
        state = states.get(file_id)
        if not state:
            skipped.append(f"{file_id} (нет завершённого состояния)")
            continue
        predictions.append({
            "case_id": case_id,
            "file_id": file_id,
            "protocol": state.get("protocol") or "",
            "decisions": state.get("decisions") or [],
            "action_items": state.get("action_items") or [],
            "meeting_date": state.get("meeting_date"),
            "provider": (state.get("provider") or ""),
        })
    return {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "predictions": predictions,
        "skipped": skipped,
    }


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Сбор predictions из реальных прогонов пайплайна")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--db", help=f"SQLite статусов (по умолчанию {DEFAULT_DB})")
    source.add_argument("--state-json", nargs="+", help="JSON-файлы состояний (GET /state/{file_id})")
    parser.add_argument("--case-map", required=True,
                        help='JSON вида {"<file_id>": "<case_id>"}')
    parser.add_argument("--out", required=True, help="Куда сохранить predictions JSON")
    args = parser.parse_args(argv)

    states = load_state_from_files(args.state_json) if args.state_json else load_state_from_db(args.db)

    with open(args.case_map, "r", encoding="utf-8") as handle:
        case_map = json.load(handle)
    if not isinstance(case_map, dict) or not case_map:
        print("❌ case-map должен быть непустым объектом {file_id: case_id}")
        return 1

    report = build_predictions(states, case_map)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)

    print(f"✅ Predictions: {len(report['predictions'])} кейсов -> {args.out}")
    if report["skipped"]:
        print(f"⚠️  Пропущено: {', '.join(report['skipped'])}")
    return 0 if report["predictions"] else 1


if __name__ == "__main__":
    _force_utf8_console()
    sys.exit(main())
