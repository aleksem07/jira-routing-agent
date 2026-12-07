"""Compare routing on a separately labelled, approved offline holdout."""

import argparse
import hashlib
import json
import math
import os
from collections import Counter, defaultdict
from decimal import Decimal, InvalidOperation
from pathlib import Path
from time import monotonic, perf_counter
from urllib.parse import urlsplit

from .assign import AssignmentSelection, assignment_label, model_candidates
from .jira_read import Budget, DeadlineExceeded, parse_json, timestamp
from .llm import AssignmentModel, LLMError
from .model import MODEL_VERSION, LocalModel, lexical_label
from .pilot import Completion, label_pair
from .router import manual, rank_votes


MAX_HOLDOUT_BYTES = 5 * 1024 * 1024
RULES_VERSION = "ru-helpdesk-rules-v1"


def _unique_strings(items):
    if not isinstance(items, list) or not all(isinstance(item, str) and item for item in items):
        raise ValueError("Invalid holdout identifiers")
    values = frozenset(items)
    if len(values) != len(items):
        raise ValueError("Repeated holdout identifier")
    return values


def _case(row):
    case_id = row["id"]
    text = row["description"]
    approved = row.get("llm_description")
    if (not isinstance(case_id, str) or not case_id or not isinstance(text, str)
            or (approved is not None and (not isinstance(approved, str) or not approved.strip()
                                          or len(approved) > 800))):
        raise ValueError("Invalid case or approved LLM description")
    label = None if row["expected_label"] is None else label_pair(row["expected_label"])
    eligible = _unique_strings(row["eligible"])
    acceptable = _unique_strings(row["acceptable_assignees"])
    history = [(item["id"], Completion.parse(item["completion"])) for item in row["history"]]
    known = _unique_strings([ref for ref, _ in history])
    evidence = _unique_strings(row["expected_sources"])
    if (case_id in known or not acceptable <= eligible or not evidence <= known
            or (label is None and (acceptable or evidence))):
        raise ValueError("Inconsistent holdout case or labels")
    return dict(id=case_id, text=text, approved=approved, created=timestamp(row["created"]),
                label=label, eligible=eligible, acceptable=acceptable, history=history,
                evidence=evidence)


def load_holdout(path):
    with Path(path).open("rb") as stream:
        raw = stream.read(MAX_HOLDOUT_BYTES + 1)
    if len(raw) > MAX_HOLDOUT_BYTES:
        raise ValueError("Holdout exceeds size limit")
    data = parse_json(raw)
    if type(data["schema"]) is not int or data["schema"] != 1 or not data["cases"]:
        raise ValueError("Invalid holdout schema")
    if not isinstance(data["holdout_id"], str) or not data["holdout_id"].strip():
        raise ValueError("Invalid holdout ID")
    cases = [_case(row) for row in data["cases"]]
    _unique_strings([case["id"] for case in cases])
    return data["holdout_id"], hashlib.sha256(raw).hexdigest(), cases, data.get("llm_approval")


def _route(case, classify, selection=None):
    label = (classify(case["text"]) if selection is None else assignment_label(case["text"], classify))
    if label is None:
        return label, frozenset(), manual("unclear_request")
    if not case["eligible"]:
        return label, frozenset(), manual("no_eligible_employee")
    history = [(ref, record) for ref, record in case["history"]
               if record.label == label and record.worker in case["eligible"] and record.confirmed < case["created"]]
    sources = frozenset(ref for ref, _ in history)
    if not history:
        return label, sources, manual("no_confirmed_experience")
    if selection is None:
        votes = defaultdict(list)
        for ref, record in history:
            votes[record.worker].append((ref, ref, record.at))
        return label, sources, rank_votes(votes)
    aliases = {f"S{index}": item for index, item in enumerate(history, 1)}
    candidates, workers = model_candidates([(alias, record.worker, record.at) for alias, (_, record) in aliases.items()])
    try:
        choice = selection.choose(label, candidates, Budget(monotonic() + 10, 0))
    except DeadlineExceeded:
        decision = manual("llm_budget_exhausted")
    except LLMError as error:
        decision = manual(error.reason)
    else:
        decision = manual("llm_manual") if choice is None else {
            "status": "prepared", "candidate": workers[choice["candidate"]],
            "evidence": [(aliases[ref][0], ref) for ref in choice["sources"]],
        }
    return label, sources, decision


def _measure(cases, classify, *, verifier=None, prices=None, selection=None):
    reasons = Counter()
    candidates = Counter()
    withheld = defaultdict(Counter)
    discrepancies = []
    latency = []
    decisions = []
    correct = labels = evidence = llm_calls = metered = input_tokens = output_tokens = 0
    fully_correct = supported = selection_attempts = 0
    for case_number, case in enumerate(cases, start=1):
        started = perf_counter()
        label, sources, decision = _route(case, classify, selection)
        if selection is not None and sources:
            selection_attempts += 1
        label_matches = label == case["label"]
        evidence_matches = sources == case["evidence"]
        assignee_matches = decision.get("candidate") in case["acceptable"]
        fully_matches = label_matches and assignee_matches and evidence_matches
        labels += label_matches
        evidence += evidence_matches
        if verifier is not None and decision["status"] == "prepared":
            reason = "llm_not_approved"
            if case["approved"] is not None:
                reason, usage = verifier.confirm_measured(case["approved"], label)
                if reason not in {"unclear_request", "llm_hidden_unicode"}:
                    llm_calls += 1
                if usage is not None:
                    metered += 1
                    input_tokens += usage[0]
                    output_tokens += usage[1]
            if reason is not None:
                outcome = "fully_correct" if fully_matches else "incorrect"
                withheld[reason][outcome] += 1
                decision = manual(reason)
        latency.append((perf_counter() - started) * 1_000)
        decisions.append(decision.get("candidate"))

        checks = []
        if not label_matches:
            checks.append("label_mismatch")
        if not evidence_matches:
            checks.append("evidence_mismatch")
        discrepancy = {"case_number": case_number, "checks": checks}
        if decision["status"] == "prepared":
            candidates[decision["candidate"]] += 1
            correct += label_matches and assignee_matches
            fully_correct += fully_matches
            selected = {card for card, _ in decision["evidence"]}
            supported += label_matches and assignee_matches and bool(selected) and selected <= case["evidence"]
            if selection is not None and not selected <= case["evidence"]:
                checks.append("selected_evidence_mismatch")
            if not case["acceptable"]:
                checks.append("unexpected_recommendation")
            elif not assignee_matches:
                checks.append("assignee_mismatch")
        else:
            reason = decision["reason"]
            reasons[reason] += 1
            if case["acceptable"]:
                checks.append("missed_recommendation")
            discrepancy["manual_reason"] = reason
        if checks:
            discrepancies.append(discrepancy)
    count = len(cases)
    issued = sum(candidates.values())
    report = {
        "cases": count, "label_exact_matches": labels, "evidence_exact_matches": evidence,
        "recommendations": issued, "correct_recommendations": correct,
        "incorrect_recommendations": issued - correct,
        "precision": correct / issued if issued else None, "coverage": issued / count,
        "fully_correct_recommendations": fully_correct,
        "full_precision": fully_correct / issued if issued else None,
        "supported_recommendations": supported, "supported_precision": supported / issued if issued else None,
        "manual_reasons": dict(sorted(reasons.items())), "discrepancies": discrepancies,
        "recommended_workers": len(candidates),
        "largest_worker_share": max(candidates.values()) / issued if issued else None,
        "p95_ms": round(sorted(latency)[math.ceil(count * 0.95) - 1], 3),
    }
    if verifier is not None:
        cost = None if prices is None or not metered else (
            prices[0] * input_tokens + prices[1] * output_tokens
        ) / Decimal(1_000_000)
        report["llm"] = dict(calls=llm_calls, metered_calls=metered, unmetered_calls=llm_calls - metered,
                             input_tokens=input_tokens, output_tokens=output_tokens,
                             metered_cost=str(cost) if cost is not None else None,
                             withheld_recommendations={
                                 reason: dict(fully_correct=counts["fully_correct"], incorrect=counts["incorrect"])
                                 for reason, counts in sorted(withheld.items())
                             })
    if selection is not None:
        report["selection_attempts"] = selection_attempts
    return report, decisions


def _compare_selections(local, auto):
    counts = dict.fromkeys(("same_candidate", "different_candidate", "local_only", "auto_only", "both_manual"), 0)
    for baseline, selected in zip(local, auto):
        if baseline is None:
            outcome = "both_manual" if selected is None else "auto_only"
        elif selected is None:
            outcome = "local_only"
        else:
            outcome = "same_candidate" if baseline == selected else "different_candidate"
        counts[outcome] += 1
    return counts


def evaluate(cases, *, verifier=None, prices=None, auto_model=None):
    if not cases:
        raise ValueError("An evaluation requires at least one case")
    model = LocalModel()
    rules, _ = _measure(cases, lexical_label)
    local, local_choices = _measure(cases, model.classify)
    result = {RULES_VERSION: rules, MODEL_VERSION: local}
    if verifier is not None:
        verified, _ = _measure(cases, model.classify, verifier=verifier, prices=prices)
        result[MODEL_VERSION + "+llm"] = verified
    if auto_model is not None:
        auto, auto_choices = _measure(cases, model.classify, selection=AssignmentSelection(auto_model))
        auto["compared_with_local"] = _compare_selections(local_choices, auto_choices)
        result[MODEL_VERSION + "+auto"] = auto
    return result


def _approved_verifier(approval, environment):
    from .llm import LLMClassifier

    url, model = environment.get("LLM_BASE_URL", ""), environment.get("LLM_MODEL", "")
    if (not isinstance(approval, dict) or not isinstance(approval.get("reference"), str)
            or not approval["reference"].strip() or approval.get("base_url") != url
            or approval.get("model") != model or urlsplit(url).scheme != "https"):
        raise ValueError("Holdout approval does not match the configured HTTPS model")
    return LLMClassifier(url, model, environment.get("LLM_API_KEY", ""))


def main(argv=None):
    parser = argparse.ArgumentParser(description="Compare routing on an independent holdout")
    parser.add_argument("holdout")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--llm", action="store_true", help="use approved descriptions and provider")
    mode.add_argument("--auto", action="store_true", help="compare selection by a loopback model, with no Jira access")
    parser.add_argument("--env-file", help="model settings for --auto")
    parser.add_argument("--input-per-million", type=Decimal)
    parser.add_argument("--output-per-million", type=Decimal)
    args = parser.parse_args(argv)
    if args.env_file and not args.auto:
        parser.error("--env-file requires --auto")
    prices = (args.input_per_million, args.output_per_million)
    if prices == (None, None):
        prices = None
    elif not args.llm or not all(price is not None and price.is_finite() and price >= 0 for price in prices):
        parser.error("Both nonnegative token prices require --llm")
    try:
        holdout_id, digest, cases, approval = load_holdout(args.holdout)
        verifier = _approved_verifier(approval, os.environ) if args.llm else None
        auto_model = AssignmentModel.from_environment(args.env_file) if args.auto else None
        report = evaluate(cases, verifier=verifier, prices=prices, auto_model=auto_model)
    except (OSError, InvalidOperation, KeyError, TypeError, ValueError, RecursionError):
        parser.exit(2, "Invalid holdout, LLM approval, or pricing\n")
    output = {"holdout_id": holdout_id, "holdout_sha256": digest, "results": report}
    if auto_model is not None:
        output["auto_model"] = auto_model.model
    print(json.dumps(output, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
