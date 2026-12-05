"""Локальная классификация коротких описаний работ для очереди ИБ.

Две независимые TF-IDF-модели ближайшего примера предсказывают операцию и
систему. Прототипы описывают виды работ, не содержат заявок или сотрудников.
Словарь объединяет русские формы и сокращения. Для действия требуется
однозначное лексическое основание и согласие с предсказанием модели.
"""

import math
import re
import unicodedata
from collections import Counter
from functools import lru_cache


MODEL_VERSION = "ru-helpdesk-tfidf-v1"

_PATTERNS = {
    "revoke": r"(?:отключ|отключен|отзыв|отозв|отозван|аннулир|прекра[тщ]|лишить|деактивир|деактивац|заблокир|блокировк|закры[тл]|убра[тл])\w*",
    "grant": r"(?:подключ|подсоедин|выда[тнлч]|выдать|выдели|предостав|откры[тл]|добав|оформи|разреши|созда)\w*",
    "reset": r"(?:сброс|сброш|сбрас|перепривяз|перепривяж|переустанов|переустановк)\w*",
    "unlock": r"(?:разблок|разблоч)\w*",
    "vpn": r"(?:vpn|впн)",
    "gitlab": r"(?:gitlab|гитлаб)\w*",
    "mfa": r"(?:mfa|2fa|мфа)",
    "ad": r"(?:ad|ад)",
}
_FORMS = {name: re.compile(pattern) for name, pattern in _PATTERNS.items()}
_ACTIONS = ("revoke", "grant", "reset", "unlock")
_SYSTEMS = ("vpn", "gitlab", "mfa", "ad")
SUPPORTED_LABELS = frozenset({
    ("revoke", "vpn"), ("grant", "vpn"), ("revoke", "gitlab"),
    ("grant", "gitlab"), ("reset", "mfa"), ("unlock", "ad"),
})
_PHRASES = (
    (r"\bactive\s+directory\b", " ad "),
    (r"\b(?:удаленн\w*\s+(?:доступ\w*|подключени\w*)|виртуальн\w*\s+частн\w*\s+сет\w*)\b", " vpn "),
    (r"\b(?:двухфакторн\w*|многофакторн\w*)\s+(?:аутентификац\w*|проверк\w*|защит\w*)\b", " mfa "),
    (r"\b(?:сня\w*|сним\w*)\s+блокировк\w*\b", " разблокировать "),
)
_STOP = {
    "в", "во", "с", "со", "по", "для", "на", "к", "после", "у", "и", "о",
    "доступ", "доступа", "доступу", "доступом", "сотрудника", "сотруднику",
    "пользователя", "пользователю", "нужно", "нужен", "прошу", "клиента",
}

# Эти выражения снижают число ошибочных классификаций. Полномочия и записи
# остаются за исполнителем даже при пропуске любого текста этим фильтром.
_ABSTAIN = re.compile(
    r"\b(?:не|нет|нельзя|без|или|либо|и|затем|потом|также|кроме|отмен\w*|вместо|"
    r"консультаци\w*|уточн\w*|аудит\w*|отчет\w*|статистик\w*|неясн\w*|возможн\w*|"
    r"предполож\w*|наверно\w*|игнор\w*|назнач\w*|переназнач\w*|"
    r"инструкци\w*|исполнител\w*|игнорируй|укажи|назначь|assignee|"
    r"assign|ignore|system|assistant|prompt|инъекци\w*)\b|[<>?;]|[.!]\s*\S"
)
_PROTOTYPES = {
    "revoke": (
        "Отзыв права сотрудника", "Отключить учётную запись",
        "Закрыть действующий доступ", "Аннулировать ранее выданные права",
        "Отозвать права после завершения договора", "Деактивировать учётный доступ",
    ),
    "grant": (
        "Выдать право на работу", "Предоставить доступ новому пользователю",
        "Подключить сотрудника к ресурсу", "Открыть доступ новому специалисту",
        "Оформить подключение в подразделении", "Добавить инженера в проект",
    ),
    "reset": (
        "Сбросить второй фактор сотрудника", "Сброс аутентификации для нового телефона",
        "Перепривязать токен приложения", "Переустановить фактор после смены телефона",
    ),
    "unlock": (
        "Разблокировать учётную запись", "Снять блокировку профиля",
        "Разблокировка аккаунта после ошибочных попыток", "Разблокировать вход",
    ),
    "vpn": ("VPN", "Корпоративный ВПН", "Удалённый доступ", "Виртуальная частная сеть"),
    "gitlab": ("GitLab", "Корпоративный Гитлаб", "Проект в GitLab"),
    "mfa": ("MFA", "2FA", "Двухфакторная аутентификация", "Многофакторная защита"),
    "ad": ("AD", "Active Directory", "Доменная учётная запись в AD"),
}


def _normalize(text):
    return unicodedata.normalize("NFKC", text).casefold().replace("ё", "е")


def _tokens(text):
    for pattern, replacement in _PHRASES:
        text = re.sub(pattern, replacement, text)
    tokens = []
    for token in re.findall(r"[a-zа-я0-9]+", text):
        symbol = next((name for name, rule in _FORMS.items() if rule.fullmatch(token)), token)
        if symbol not in _STOP:
            tokens.append(symbol)
    return tokens


class _PrototypeIndex:
    """Косинусная близость к ближайшей эталонной фразе для каждой метки."""

    def __init__(self, labels):
        examples = [(label, _tokens(_normalize(phrase))) for label in labels
                    for phrase in _PROTOTYPES[label]]
        counts = Counter(token for _, tokens in examples for token in set(tokens))
        # Явное название действия или системы надёжнее общих слов «профиль»
        # и «инженер», встречающихся в описаниях разных типов работ.
        self.weights = {token: (3 if token in labels else 1)
                        * (1 + math.log((len(examples) + 1) / (count + 1)))
                        for token, count in counts.items()}
        self.examples = [(label, self._vector(tokens)) for label, tokens in examples]

    def _vector(self, tokens):
        values = {token: count * self.weights[token] for token, count in Counter(tokens).items()
                  if token in self.weights}
        norm = math.sqrt(sum(weight * weight for weight in values.values()))
        return {token: weight / norm for token, weight in values.items()}

    def predict(self, tokens):
        query = self._vector(tokens)
        scores = {}
        for label, example in self.examples:
            similarity = sum(weight * query.get(token, 0) for token, weight in example.items())
            scores[label] = max(scores.get(label, 0), similarity)
        first, second = sorted(scores, key=scores.get, reverse=True)[:2]
        if scores[first] < 0.30 or scores[first] - scores[second] < 0.10:
            return None
        return first


@lru_cache(maxsize=1)
def _indices():
    return _PrototypeIndex(_ACTIONS), _PrototypeIndex(_SYSTEMS)


def _lexical_features(text):
    if not isinstance(text, str) or not text.strip() or len(text) > 800:
        return None
    normalized = _normalize(text)
    if _ABSTAIN.search(normalized):
        return None
    tokens = _tokens(normalized)
    # Незнакомые латинские имена могут обозначать другую систему,
    # например «удалённый доступ в CloudDesk». Такое уточняет дежурный.
    if any(re.search("[a-z]", token) and token not in _ACTIONS + _SYSTEMS for token in tokens):
        return None
    if re.search(r"удаленн\w*\s+доступ\w*\s+(?:к|в|через)\s+", normalized):
        return None
    actions = set(tokens).intersection(_ACTIONS)
    systems = set(tokens).intersection(_SYSTEMS)
    if len(actions) != 1 or len(systems) != 1:
        return None
    pair = next(iter(actions)), next(iter(systems))
    return (pair, tokens) if pair in SUPPORTED_LABELS else None


def lexical_label(text):
    features = _lexical_features(text)
    return features[0] if features is not None else None


class LocalModel:
    """Возвращает только поддержанную пару (операция, система) либо None."""

    version = MODEL_VERSION

    def classify(self, text: str):
        features = _lexical_features(text)
        if features is None:
            return None
        label, tokens = features
        action_index, system_index = _indices()
        pair = action_index.predict(tokens), system_index.predict(tokens)
        return pair if pair == label else None
