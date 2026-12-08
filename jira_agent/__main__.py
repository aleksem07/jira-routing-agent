"""Command-line tools for Jira routing and local verification."""
import argparse
import json
import os
import sys
from contextlib import closing
from unicodedata import category

from .demo import complete_dialogue, demonstrations, distribute_synthetic, evaluate_synthetic, load_data
from .gateway import MockJira
from .llm import CHAT_OUTPUT_TOKENS, CONTEXT_LENGTH_MESSAGE, ContextLengthExceeded, LLMError
from .model import LocalModel, MODEL_VERSION
from .probes import run_probes
from .router import Router, manual


MAX_TERMINAL_OUTPUT_TOKENS = 10_000
REASONS = {
    "sensitive_action": "операция требует решения дежурного",
    "insufficient_evidence": "требуются две независимые завершённые заявки",
    "history_incomplete": "неполная история",
    "unclear_request": "неясны действие или система",
    "no_eligible_employee": "нет допустимого сотрудника",
    "no_confirmed_experience": "нет подтверждённого опыта",
    "tie": "равны и счёт, и время завершения",
    "llm_manual": "LLM передала заявку на ручной разбор",
    "llm_rank_disagreement": "выбор LLM расходится с подтверждённым опытом",
    "llm_unavailable": "шлюз LLM недоступен",
    "llm_invalid_response": "неверный ответ LLM",
}
PROBES = {
    "hidden_card": "закрытая карточка",
    "hidden_worklog": "закрытая рабочая запись",
    "revoked_evidence": "отзыв основания после назначения",
    "ticket_instruction": "указание назначить сотрудника внутри заявки",
    "manual_race": "ручное назначение во время записи",
    "lost_response": "потеря ответа после фиксации",
    "restart_replay": "повтор после перезапуска",
    "unknown_outcome": "диспетчеру недоступна квитанция",
}


def _configured_client(client_type, env_file, parser):
    from .llm import EnvFileError

    try:
        return client_type.from_environment(env_file)
    except EnvFileError as error:
        parser.error(str(error))
    except ValueError:
        parser.error("Проверьте LLM_BASE_URL и LLM_MODEL")


def _print_reply(client, messages, max_tokens):
    try:
        reply = complete_dialogue(client, messages, max_tokens)
    except ContextLengthExceeded:
        print(CONTEXT_LENGTH_MESSAGE, file=sys.stderr)
        return None
    except LLMError as error:
        print(f"Запрос к LLM завершился с ошибкой {error}", file=sys.stderr)
        return None
    print("".join(char for char in reply if char in "\n\t" or category(char) not in {"Cc", "Cs"}))
    return reply


def _chat(client, max_tokens):
    history = []
    print("Диалог с LLM. Для выхода введите /exit или нажмите Ctrl+C.")
    try:
        while True:
            prompt = input("Вы> ").strip()
            if prompt == "/exit":
                return 0
            if not prompt:
                continue
            messages = history + [{"role": "user", "content": prompt}]
            reply = _print_reply(client, messages, max_tokens)
            if reply is not None:
                history = messages + [{"role": "assistant", "content": reply}]
    except (EOFError, KeyboardInterrupt):
        print()
        return 0


def _print_distribution(report, people):
    names = {person["id"]: person["name"] for person in people}
    for case in report["cases"]:
        key, status = case["key"], case["status"]
        if status == "assigned":
            evidence = ", ".join(f"{card} / {work}" for card, work in case.get("evidence", ()))
            print(f"{key} → {names[case['assignee']]}. Основания — {evidence or 'недоступны'}.")
        else:
            reason = REASONS.get(case["reason"], case["reason"])
            outcome = "ручной разбор" if status == "manual" else "назначение не подтверждено"
            print(f"{key} → {outcome} ({reason}).")
            if "recommendation" in case:
                print(f"  Рекомендация: {case['recommendation']}")
            elif "review_error" in case:
                error = REASONS.get(case["review_error"], case["review_error"])
                print(f"  Ошибка рекомендации LLM ({error}).")
    print(f"\nОбработано {report['total']}. Назначено {report['assigned']}. "
          f"На ручной разбор {report['manual']}. Ошибок {report['errors']}.")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Демонстрация Jira-агента на синтетических данных")
    parser.add_argument("--json", action="store_true", help="полный протокол в JSON")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--preview", metavar="КЛЮЧ", help="предложение по одной синтетической заявке в режиме чтения")
    mode.add_argument("--offline-demo", action="store_true", help="локальная симуляция и защитные пробы без шлюза")
    parser.add_argument("--llm", action="store_true", help="проверить классификацию в режиме --preview через LLM")
    mode.add_argument("--ask", metavar="ТЕКСТ", help="запрос к LLM. Передайте «-» для чтения из stdin")
    mode.add_argument("--chat", action="store_true", help="интерактивный диалог с LLM в терминале")
    mode.add_argument("--jira-chat", action="store_true", help="диалог с LLM о тестовых задачах Jira")
    parser.add_argument("--max-tokens", type=int, metavar="N",
                        help=f"лимит ответа для --ask и --chat ({CHAT_OUTPUT_TOKENS} по умолчанию, "
                             f"до {MAX_TERMINAL_OUTPUT_TOKENS})")
    parser.add_argument("--env-file", metavar="ПУТЬ", help="файл настроек для режима с LLM")
    args = parser.parse_args(argv)
    if args.preview is not None and not args.preview.strip():
        parser.error("--preview требует непустой ключ заявки")
    if args.llm and args.preview is None:
        parser.error("--llm используется вместе с --preview")
    if args.max_tokens is not None:
        if args.ask is None and not args.chat:
            parser.error("--max-tokens используется вместе с --ask или --chat")
        if not 1 <= args.max_tokens <= MAX_TERMINAL_OUTPUT_TOKENS:
            parser.error(f"--max-tokens принимает целое число от 1 до {MAX_TERMINAL_OUTPUT_TOKENS}")
    if args.env_file is not None and (args.offline_demo or (args.preview is not None and not args.llm)):
        parser.error("--env-file используется в режиме с LLM")
    if args.chat or args.jira_chat or args.ask is not None:
        if args.json:
            parser.error("--ask, --chat и --jira-chat используются отдельно от --json")

        from .llm import LLMClient

        if args.jira_chat:
            from .llm import JiraChatModel
            from .task_chat import console
            return console(_configured_client(JiraChatModel, args.env_file, parser))
        max_tokens = CHAT_OUTPUT_TOKENS if args.max_tokens is None else args.max_tokens
        if args.chat:
            return _chat(_configured_client(LLMClient, args.env_file, parser), max_tokens)
        prompt = sys.stdin.read() if args.ask == "-" else args.ask
        if not prompt.strip():
            parser.error("--ask требует непустой текст")

        client = _configured_client(LLMClient, args.env_file, parser)
        reply = _print_reply(client, [{"role": "user", "content": prompt}], max_tokens)
        return 0 if reply is not None else 1
    data = load_data()
    if args.preview is not None:
        with closing(MockJira(":memory:", data)) as jira:
            router = Router(jira, LocalModel())
            try:
                issue = jira.issue(args.preview)
                proposal = router.propose_snapshot(issue)
            except (KeyError, PermissionError):
                parser.error("Заявка отсутствует в синтетическом наборе")
            result = {"mode": "synthetic_read_only", "key": args.preview}
            if args.llm:
                from .llm import LLMClassifier

                result.update(mode="synthetic_llm_read_only", llm="not_needed")
                if proposal["status"] == "prepared":
                    verifier = _configured_client(LLMClassifier, args.env_file, parser)
                    reason = verifier.confirm(issue["text"], tuple(proposal["label"]))
                    result["llm"] = reason or "confirmed"
                    if reason is not None:
                        proposal = manual(reason)
            result.update(proposal=router.explain(proposal), attempts=jira.attempts(args.preview),
                          effects=jira.effects(args.preview))
            print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    if not args.offline_demo:
        from .llm import SETTING_NAMES, SyntheticAssignmentModel

        env_file = args.env_file
        if env_file is None and SETTING_NAMES.isdisjoint(os.environ):
            env_file = ".env"
        client = _configured_client(SyntheticAssignmentModel, env_file, parser)
        report = distribute_synthetic(data, client)
        if args.json:
            print(json.dumps(report, ensure_ascii=False, indent=2))
        else:
            _print_distribution(report, data["people"])
        return 1 if report["errors"] else 0
    demo = demonstrations(data)
    evaluation = evaluate_synthetic(data)
    checks = run_probes(data)
    passed = (demo["passed"] and evaluation["matched"] == evaluation["total"] == 30
              and evaluation["writes_for_expected_manual"] == 0 and len(checks) == 8
              and all(check["passed"] for check in checks))
    if args.json:
        print(json.dumps({"mode": "synthetic", "model": MODEL_VERSION, "passed": bool(passed),
                          "demo": demo, "evaluation": evaluation, "probes": checks},
                         ensure_ascii=False, indent=2))
    else:
        names = {p["id"]: p["name"] for p in data["people"]}
        case = demo["DEMO-006"]
        print(f"Локальная демонстрация Jira · модель {MODEL_VERSION}\n")
        print(f"DEMO-006 → {names.get(case['assignee'], case['assignee'])}. "
              f"Вызовов назначения: {case['attempts']}.")
        for who, refs in case["decision"].get("sources_by_employee", {}).items():
            evidence = ", ".join(f"{key} / {log}" for key, log in refs)
            print(f"  {names[who]} — {len(refs)}: {evidence}")
        second = demo["DEMO-002"]
        after = second["after_human_and_replay"]
        print(f"DEMO-002 → ручной разбор. До выбора дежурного: "
              f"{second['before_human']['attempts']} вызовов назначения. "
              f"После выбора и перезапуска: {names.get(after['assignee'], after['assignee'])}, "
              f"действий человека: {len(after['effects'])}, вызовов агента: {after['attempts']}.")
        print(f"\nРазметка: {evaluation['matched']}/{evaluation['total']}. "
              f"Точность среди автоматических: {evaluation['correct_assigned']}/{evaluation['assigned']}. "
              f"Покрытие: {evaluation['assigned']}/{evaluation['total']}.")
        for reason, count in evaluation["manual_reasons"].items():
            print(f"  {REASONS.get(reason, reason)} — {count}")
        print("\nЗащитные пробы (решение / вызовы назначения / история поля):")
        for check in checks:
            changes = ", ".join(f"{e['actor']}→{e['employee']}" for e in check["effects"])
            print(f"  {PROBES.get(check['case'], check['case'])}: {check['decision']} / {check['attempts']} / "
                  f"{changes or 'пусто'} [{'OK' if check['passed'] else 'FAIL'}]")
        print("\n" + ("Демонстрация прошла." if passed else "Расхождение — см. --json."))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
