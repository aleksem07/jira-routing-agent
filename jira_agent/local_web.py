"""Local browser access to the LLM demos on synthetic data."""
import argparse
import json
from functools import partial
from socketserver import ThreadingMixIn
from threading import Lock
from wsgiref.simple_server import WSGIRequestHandler, WSGIServer, make_server

from .demo import complete_dialogue, distribute_synthetic, load_data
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
  <section>
    <h2><label for="question">Вопрос к LLM</label></h2>
    <form id="ask">
      <textarea id="question" rows="3" maxlength="4000" required></textarea>
      <button>Отправить вопрос</button>
    </form>
  </section>
  <section>
    <h2>Синтетические заявки</h2>
    <button id="distribute">Прогнать 30 заявок</button>
  </section>
  <section id="report" hidden>
    <h2>Результат</h2>
    <pre id="result" aria-live="polite"></pre>
  </section>
</main>
<script>
  const result = document.getElementById('result');
  const buttons = document.querySelectorAll('button');

  function formatDistribution(report) {
    const summary = `Обработано ${report.total}. Назначено ${report.assigned}. ` +
      `На ручной разбор ${report.manual}. Ошибок ${report.errors}.`;
    const rows = report.cases.map(item => {
      if (item.status === 'assigned') {
        return `${item.key}: ${item.assignee}. Основания: ${item.evidence.map(ref => ref.join(' / ')).join(', ')}.`;
      }
      const note = item.recommendation || item.review_error || '';
      return `${item.key}: ${item.reason}. ${note}`;
    });
    return [summary, '', ...rows].join('\\n');
  }

  async function run(path, body, waiting, format) {
    document.getElementById('report').hidden = false;
    result.textContent = waiting;
    buttons.forEach(button => button.disabled = true);
    try {
      const response = await fetch(path, {
        method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body)
      });
      const data = await response.json();
      result.textContent = response.ok ? format(data) : (data.message || data.error);
    } catch (error) {
      result.textContent = 'Связь с локальным сервисом прервана.';
    } finally {
      buttons.forEach(button => button.disabled = false);
    }
  }

  document.getElementById('ask').addEventListener('submit', event => {
    event.preventDefault();
    run('/api/ask', {question: document.getElementById('question').value}, 'Ожидаем ответ LLM…', data => data.answer);
  });
  document.getElementById('distribute').addEventListener('click', () => {
    run('/api/distribute', {}, 'Прогон выполняется. Возможна пауза перед 21-м запросом…', formatDistribution);
  });
</script>
</html>
""".encode("utf-8")


def respond(start_response, status, body, content_type="application/json"):
    if content_type == "application/json":
        body = json.dumps(body).encode("utf-8")
    start_response(status, [
        ("Content-Type", content_type), ("Content-Length", str(len(body))), ("Cache-Control", "no-store"),
        ("X-Content-Type-Options", "nosniff"), ("X-Frame-Options", "DENY"),
    ])
    return [body]


def create_app(ask_model, distribution_model, port):
    hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
    in_progress = Lock()

    def app(environ, start_response):
        host = environ.get("HTTP_HOST")
        if host not in hosts or environ.get("HTTP_ORIGIN") not in (None, f"http://{host}"):
            return respond(start_response, "403 Forbidden", {"error": "Откройте страницу по её локальному URL."})
        path, method = environ.get("PATH_INFO"), environ.get("REQUEST_METHOD")
        if path == "/" and method == "GET":
            return respond(start_response, "200 OK", PAGE, "text/html; charset=utf-8")
        if path not in {"/api/ask", "/api/distribute"} or method != "POST":
            return respond(start_response, "404 Not Found", {"error": "Действие недоступно."})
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

        if not in_progress.acquire(blocking=False):
            return respond(start_response, "409 Conflict", {"error": "Другой запрос уже выполняется."})
        try:
            if path == "/api/ask":
                answer = complete_dialogue(ask_model, [{"role": "user", "content": question}])
                result = {"answer": answer}
            else:
                result = distribute_synthetic(load_data(), distribution_model())
                result.pop("model")
        except LLMError as error:
            return respond(start_response, "502 Bad Gateway", {
                "error": error.reason, "message": f"Ошибка LLM ({error.reason}).",
            })
        finally:
            in_progress.release()
        return respond(start_response, "200 OK", result)

    return app


class WebServer(ThreadingMixIn, WSGIServer):
    daemon_threads = True


class RequestHandler(WSGIRequestHandler):
    timeout = 5

    def log_message(self, format, *args):
        pass


def main(argv=None):
    parser = argparse.ArgumentParser(description="Local web interface for synthetic LLM demos")
    parser.add_argument("--bind", default="127.0.0.1", choices=("127.0.0.1", "0.0.0.0"))
    parser.add_argument("--port", type=int, default=PORT)
    parser.add_argument("--env-file", required=True)
    args = parser.parse_args(argv)
    if not 1 <= args.port <= 65535:
        parser.error("--port must be between 1 and 65535")
    try:
        settings = LLMSettings.load(args.env_file)
        ask_model = settings.client(LLMClient)
    except (EnvFileError, ValueError):
        parser.error("Проверьте файл настроек LLM.")

    # A fresh model per run preserves the CLI's request quota and retry behavior.
    app = create_app(ask_model, partial(settings.client, SyntheticAssignmentModel), args.port)
    with make_server(args.bind, args.port, app, server_class=WebServer, handler_class=RequestHandler) as server:
        server.serve_forever()


if __name__ == "__main__":
    main()
