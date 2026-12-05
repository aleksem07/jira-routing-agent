# jira-routing-agent

## О проекте

Сервис рекомендует исполнителя новой заявки ИБ по подтверждённым завершённым работам того же класса. Ответ содержит основания выбора. Исполнителя назначает дежурный в Jira.

## Запуск

Требуется Python 3.9+ со стандартной библиотекой и SQLite. Из корня репозитория запустите локальную проверку на синтетических данных. Она моделирует назначения во временных базах SQLite и работает без сетевого доступа и настроек Jira.

```sh
python3 -B -m jira_agent
```

После настройки интеграции проверьте параметры и снимок, затем запустите HTTP-сервис на `127.0.0.1:8765`.

```sh
python3 -B -m jira_agent.pilot --check-config
python3 -B -m jira_agent.pilot --port 8765
```

## Интеграция с Jira Data Center

1. Настройте отдельную служебную учётную запись для чтения, группы Jira, поле подтверждённой работы и снимок истории с SHA-256.
2. Передайте процессу настройки `JIRA_PILOT_*` из [env.example](env.example). Режим `shadow` выдаёт рекомендации участникам сверки. После [оценки рекомендаций](#оценка-рекомендаций) и проверки прав владелец проекта вручную включает `operator` для дежурных. Режим `off` отключает выдачу рекомендаций.
3. Отправьте `GET /v1/recommendations/SEC-101` с заголовком `Authorization: Bearer <личный Jira-токен>` и ключом заявки вашего проекта. Проверьте рекомендацию с основаниями или код причины ручного разбора.

Формат снимка, права, развёртывание за TLS и отдельная настройка LLM описаны в [инструкции интеграции](INTEGRATION.md). Формат ответа и HTTP-коды приведены в [контракте API](INTEGRATION.md#контракт-http-api).

## Проверка работы

```sh
python3 -B -m jira_agent.ci
python3 -B -m jira_agent --preview DEMO-001
python3 -B -m jira_agent --preview DEMO-002
```

Первая команда запускает тесты и статическую проверку, а затем проверяет, что тест обнаруживает попытку назначения при отключении защиты от неполной истории. `--preview` печатает JSON с результатом в `proposal`. Для `DEMO-001` ожидается `proposal.status: prepared` и кандидат `anna`. Для `DEMO-002` ожидаются `proposal.status: manual` и `proposal.reason: history_incomplete`. В обоих случаях `attempts: 0` и `effects: []`. Флаг `--json` у запуска без `--preview` выводит полный отчёт локальной проверки.

### Оценка рекомендаций

Запустите оценщик из корня проекта на [синтетическом примере](jira_agent/data/holdout.json). Команда выводит JSON в терминал и работает без сетевого доступа и настроек.

```sh
python3 -B -m jira_agent.evaluation jira_agent/data/holdout.json
```

Для оценки своей размеченной выборки передайте путь к её файлу. Флаг `--llm` добавляет сравнение с подтверждением метки через согласованный шлюз. [Разбор отчёта примера](INTEGRATION.md#пример-отчёта) · [Формат выборки и переход в `operator`](INTEGRATION.md#отдельная-оценка-классификации-и-llm)

## Навыки для ревью

Откройте `jira-pilot` как рабочую папку клиента и выберите навык в [каталоге проекта](AGENTS.md#навыки-для-ревью). Общие инструкции Agent Skills находятся в `.agents/skills`.

- В Codex укажите в запросе `$jira-spec-check`. В OpenCode, Cursor, Gemini CLI и клиентах GitHub Copilot с поддержкой Agent Skills попросите применить навык `jira-spec-check` к своей задаче. [Codex](https://learn.chatgpt.com/docs/build-skills#where-codex-loads-local-skills) · [OpenCode](https://opencode.ai/docs/skills/) · [Cursor](https://cursor.com/docs/skills) · [Gemini CLI](https://geminicli.com/docs/cli/skills/) · [GitHub Copilot](https://docs.github.com/en/copilot/concepts/customizations/agent-skills)
- В Claude Code вызовите `/jira-spec-check проверь изменения контракта проекта`. Команды в `.claude/commands` передают поручение соответствующему общему навыку. [Claude Code](https://code.claude.com/docs/en/skills)
- Чтобы запустить навык по пути, напишите «Прочитай `AGENTS.md` и примени `.agents/skills/jira-spec-check/SKILL.md` к изменениям проекта». Из общей папки `education` добавьте к обоим путям префикс `jira-pilot/`. В клиенте без доступа к репозиторию используйте текст навыка и разрешённые фрагменты проекта. Если терминал недоступен, попросите статическую сверку и список проверок, требующих запуска.
