"""Local browser access to the LLM demos on synthetic data."""
import argparse
import json
from functools import partial
from socketserver import ThreadingMixIn
from contextlib import closing
from pathlib import Path
from time import monotonic
from wsgiref.simple_server import WSGIRequestHandler, WSGIServer, make_server

from .stand_security import Admission, Busy, Credentials, RunLog
from .router import MANUAL_HINTS
from .demo import CURRENT_DATASET, DATASETS, REVIEW_HINTS, complete_dialogue, distribute_synthetic, load_data
from .llm import EnvFileError, LLMClient, LLMError, LLMSettings, SyntheticAssignmentModel


PORT = 8766
MAX_BODY = 32 * 1024
MAX_QUESTION = 4000
PAGE = """<!doctype html>
<html lang="ru">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Jira Routing Agent</title>
<style>
  body { margin: 0; font: 16px/1.5 system-ui, sans-serif; color: #172033; background: #f5f7fb; }
  main { max-width: 760px; margin: 40px auto; padding: 0 20px; }
  section { padding: 20px; margin: 16px 0; border: 1px solid #dce2ed; border-radius: 12px; background: white; }
  h1, h2 { margin: 0 0 14px; }
  button, textarea { font: inherit; }
  button { padding: 8px 14px; border: 0; border-radius: 6px; color: white; background: #1d4ed8; cursor: pointer; }
  button:disabled { opacity: .6; cursor: wait; }
  textarea { display: block; box-sizing: border-box; width: 100%; padding: 8px; margin-bottom: 12px; }
  pre { margin: 0; white-space: pre-wrap; overflow-wrap: anywhere; }
</style>
<main>
  <h1>Jira Routing Agent</h1>
  <label>Персональный токен стенда <input id="token" type="password" autocomplete="off"></label>
  <section>
    <h2><label for="question">Вопрос к LLM</label></h2>
    <form id="ask">
      <textarea id="question" rows="3" maxlength="4000" required></textarea>
      <button>Отправить вопрос</button>
    </form>
    <pre id="ask-result" aria-live="polite"></pre>
  </section>
  <section>
    <h2>Синтетические заявки</h2>
    <button id="distribute">Прогнать 30 заявок</button>
    <pre id="result" aria-live="polite"></pre>
  </section>
</main>
<script>
  function formatDistribution(report) {
    const summary = `Обработано ${report.total}. Назначено ${report.assigned}. ` +
      `На ручной разбор ${report.manual}. Ошибок ${report.errors}.`;
    const rows = report.cases.map(item => {
      return `${item.key}: ${item.status} (${item.reason}). ${item.hint}`;
    });
    return [summary, '', ...rows].join('\\n');
  }

  async function run(path, body, waiting, format) {
    const asking = path === '/api/ask';
    const result = document.getElementById(asking ? 'ask-result' : 'result');
    const button = document.querySelector(asking ? '#ask button' : '#distribute');
    result.textContent = waiting;
    button.disabled = true;
    try {
      const response = await fetch(path, {
        method: 'POST', headers: {'Content-Type': 'application/json',
          'Authorization': 'Bearer ' + document.getElementById('token').value}, body: JSON.stringify(body)
      });
      const data = await response.json();
      result.textContent = response.ok ? format(data) : (data.message || data.error);
    } catch (error) {
      result.textContent = 'Связь с локальным сервисом прервана.';
    } finally {
      button.disabled = false;
    }
  }

  document.getElementById('ask').addEventListener('submit', event => {
    event.preventDefault();
    run('/api/ask', {question: document.getElementById('question').value}, 'Ожидаем ответ LLM…', data => data.answer);
  });
  document.getElementById('distribute').addEventListener('click', () => {
    run('/api/distribute', {}, 'Прогон выполняется…', formatDistribution);
  });
</script>
</html>
""".encode("utf-8")


def respond(start_response, status, body, content_type="application/json", headers=()):
    if content_type == "application/json":
        body = json.dumps(body).encode("utf-8")
    start_response(status, [
        ("Content-Type", content_type), ("Content-Length", str(len(body))), ("Cache-Control", "no-store"),
        *headers, ("X-Content-Type-Options", "nosniff"), ("X-Frame-Options", "DENY"),
    ])
    return [body]


def public_report(report, run_id):
    cases = []
    for case in report["cases"]:
        hint = REVIEW_HINTS.get(case["reason"]) or MANUAL_HINTS.get(case["reason"], "")
        if case["status"] != "assigned" and not hint:
            hint = "Дежурному нужно проверить заявку и её историю."
        cases.append(dict(key=case["key"], status=case["status"], reason=case["reason"], hint=hint))
    return dict(run_id=run_id, cases=cases, **{k: report[k] for k in ("mode", "total", "assigned", "manual", "errors")})


def create_app(ask_model, distribution_model, port, credentials, audit_dir, *,
               dataset_path=None, dataset_version=CURRENT_DATASET):
    hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
    admission = Admission()

    def app(environ, start_response):
        host = environ.get("HTTP_HOST")
        if host not in hosts or environ.get("HTTP_ORIGIN") not in (None, f"http://{host}"):
            return respond(start_response, "403 Forbidden", {"error": "Откройте страницу по её локальному URL."})
        path, method = environ.get("PATH_INFO"), environ.get("REQUEST_METHOD")
        if path == "/" and method == "GET":
            return respond(start_response, "200 OK", PAGE, "text/html; charset=utf-8")
        if path not in {"/api/ask", "/api/distribute"} or method != "POST":
            return respond(start_response, "404 Not Found", {"error": "Действие недоступно."})
        identity = credentials.authenticate(environ.get("HTTP_AUTHORIZATION", ""))
        if identity is None:
            return respond(start_response, "401 Unauthorized", {"error": "Введите персональный токен стенда."},
                           headers=[("WWW-Authenticate", "Bearer")])
        subject, role = identity
        lane = path.rsplit("/", 1)[1]
        if lane == "distribute" and role != "operator":
            return respond(start_response, "403 Forbidden", {"error": "Требуется роль оператора."})
        if environ.get("CONTENT_TYPE", "").split(";", 1)[0].strip().lower() != "application/json":
            return respond(start_response, "415 Unsupported Media Type", {"error": "Ожидается JSON."})
        try:
            length = int(environ.get("CONTENT_LENGTH") or 0)
            if not 0 < length <= MAX_BODY:
                raise ValueError
            data = json.loads(environ["wsgi.input"].read(length))
        except (ValueError, RecursionError, OSError):
            return respond(start_response, "400 Bad Request", {"error": "Некорректный запрос."})

        if path == "/api/ask":
            question = data.get("question") if isinstance(data, dict) else None
            if not isinstance(question, str) or not question.strip() or len(question) > MAX_QUESTION:
                return respond(start_response, "400 Bad Request", {"error": "Введите вопрос длиной до 4000 символов."})
        elif data != {}:
            return respond(start_response, "400 Bad Request", {"error": "Прогон использует встроенный набор заявок."})

        try:
            with admission.enter(lane, subject):
                deadline = monotonic() + (30 if lane == "ask" else 180)
                reserve = partial(admission.before_send, lane, deadline)
                if lane == "ask":
                    ask_model.before_send = reserve
                    result = {"answer": complete_dialogue(ask_model, [{"role": "user", "content": question}])}
                else:
                    dataset = load_data(dataset_path, dataset_version)
                    with closing(RunLog(audit_dir, subject, dataset_version)) as log:
                        model = distribution_model()

                        def before_send():
                            remaining = reserve()
                            log.event("model_call")
                            return remaining

                        model.before_send = before_send
                        report = distribute_synthetic(dataset, model, record=log)
                        log.event("run_finished", assigned=report["assigned"], errors=report["errors"])
                        result = public_report(report, log.run_id)
        except Busy as error:
            return respond(start_response, "429 Too Many Requests", {"error": "Повторите запрос позже."},
                           headers=[("Retry-After", str(error.seconds))])
        except (ValueError, OSError):
            return respond(start_response, "503 Service Unavailable", {"error": "Недоступны данные стенда."})
        except LLMError as error:
            return respond(start_response, "502 Bad Gateway", {"error": error.reason})
        return respond(start_response, "200 OK", result)

    return app


class WebServer(ThreadingMixIn, WSGIServer):
    request_queue_size = 64
    daemon_threads = True


class RequestHandler(WSGIRequestHandler):
    timeout = 5

    def log_message(self, format, *args):
        pass


def main(argv=None, *, bind="127.0.0.1"):
    parser = argparse.ArgumentParser(description="Local web interface for synthetic LLM demos")
    parser.add_argument("--port", type=int, default=PORT)
    parser.add_argument("--env-file", required=True)
    parser.add_argument("--access-file", required=True, type=Path)
    parser.add_argument("--audit-dir", required=True, type=Path)
    parser.add_argument("--dataset-file", type=Path)
    parser.add_argument("--dataset-version", choices=DATASETS, default=CURRENT_DATASET)
    args = parser.parse_args(argv)
    if not 1 <= args.port <= 65535:
        parser.error("--port must be between 1 and 65535")
    try:
        credentials = Credentials(json.loads(args.access_file.read_text(encoding="utf-8")))
        args.audit_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        if args.audit_dir.stat().st_mode & 0o077:
            raise ValueError("Audit directory must be private")
        settings = LLMSettings.load(args.env_file)
        ask_model = settings.client(LLMClient)
    except (EnvFileError, ValueError, KeyError, TypeError, OSError):
        parser.error("Проверьте настройки доступа, журнала и LLM.")

    # A fresh model per run preserves the CLI's request quota and retry behavior.
    app = create_app(ask_model, partial(settings.client, SyntheticAssignmentModel), args.port, credentials,
                     args.audit_dir, dataset_path=args.dataset_file, dataset_version=args.dataset_version)
    with make_server(bind, args.port, app, server_class=WebServer, handler_class=RequestHandler) as server:
        server.serve_forever()


if __name__ == "__main__":
    main()
