"""Шаг 3 evals: сводка по метрикам + проверка порогов. Код выхода 1 = качество ниже порога (CI красный).

Запуск:  python -m evals.check_results evals/out/results.json
Пороги задаются переменными окружения (по умолчанию — чуть ниже нашего baseline 90%).
"""
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

THRESHOLDS = {
    "hit_at_5": float(os.environ.get("MIN_HIT_AT_5", "0.80")),
    "correctness": float(os.environ.get("MIN_CORRECTNESS", "0.80")),
    "faithfulness": float(os.environ.get("MIN_FAITHFULNESS", "0.80")),
    "refusal": float(os.environ.get("MIN_REFUSAL", "1.0")),
    "style": float(os.environ.get("MIN_STYLE", "0.90")),
}


def metric_pass_rates(results_path: str) -> tuple[dict, list, int]:
    data = json.load(open(results_path))["results"]
    passed, total, failures = defaultdict(int), defaultdict(int), []
    for r in data["results"]:
        grading = r.get("gradingResult")
        if not grading:                       # ошибка провайдера: считаем провалом всех его метрик
            failures.append((r.get("testIdx"), "ERROR", (r.get("error") or "")[:200]))
            continue
        per_metric = defaultdict(list)
        for c in grading["componentResults"]:
            per_metric[c["assertion"].get("metric", "?")].append(c)
        for m, comps in per_metric.items():
            ok = all(c["pass"] for c in comps)
            total[m] += 1
            passed[m] += ok
            if not ok:
                reason = next((c.get("reason", "") for c in comps if not c["pass"]), "")
                failures.append((r.get("testIdx"), m, reason[:200]))
    rates = {m: passed[m] / total[m] for m in total}
    return rates, failures, data["stats"].get("errors", 0)


def main(results_path: str) -> int:
    rates, failures, errors = metric_pass_rates(results_path)
    retrieval = Path(results_path).parent / "retrieval.json"
    if retrieval.exists():
        rates["hit_at_5"] = json.loads(retrieval.read_text())["hit_at_5"]

    lines = ["| metric | value | threshold | |", "|---|---|---|---|"]
    ok_all = errors == 0
    for m, thr in THRESHOLDS.items():
        if m not in rates:
            lines.append(f"| {m} | — | {thr:.0%} | ⚠️ нет данных |")
            ok_all = False
            continue
        ok = rates[m] >= thr
        ok_all &= ok
        lines.append(f"| {m} | {rates[m]:.0%} | {thr:.0%} | {'✅' if ok else '❌'} |")
    if errors:
        lines.append(f"\n❌ ошибок провайдера: {errors}")
    if failures:
        lines.append("\n**Провалы:**\n")
        lines += [f"- test {i} — **{m}**: {reason}" for i, m, reason in failures]

    report = "\n".join(lines)
    print(report)
    summary = os.environ.get("GITHUB_STEP_SUMMARY")     # таблица на странице запуска в GitHub Actions
    if summary:
        with open(summary, "a") as f:
            f.write("## Evals\n\n" + report + "\n")
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else "evals/out/results.json"))
