"""
Guardrails for retrieval: checks on the question before the search and on the
chunks after it. There is no LLM answer step, so nothing here rewrites answers.

Five checks, each switchable per search:
  1. Question length   reject questions outside min/max characters        (input)
  2. PII redaction     mask emails, phone numbers, etc. in question/results (input + output)
  3. Confidence        "not covered" / "low confidence" when scores are weak (output)
  4. Per-source limit  at most N results from one PDF        (in retrieve.py)
  5. Chunk quality     drop chunks too short or mostly symbols (in retrieve.py)

Plus a safety screen of the question, done by the selected engine:
  builtin          regex patterns only; needs no extra packages
  presidio         Microsoft Presidio for PII (spaCy NER + pattern recognizers)
  nemo_guardrails  NVIDIA NeMo Guardrails: an input rail (Colang flow) runs the
                   checks, and its sensitive-data action masks PII
  guardrails_ai    Guardrails AI: a Guard built from custom validators
  llama_guard      Meta Llama Guard 3 (run by Ollama) classifies the question
                   into its 14 hazard categories

Optional engines are imported only when selected; a missing package raises
RuntimeError with the install command, like the cross-encoder reranker.
"""

import os
import re
from dataclasses import asdict, dataclass, field
from functools import lru_cache

import requests

from utils import config  # noqa: E402,F401  (loads the repo's .env)

INSTALL_HINT = "Install it with: pip install -r requirements-guardrails.txt"

ENGINES = {
    "builtin": "Regex patterns for prompt injection, blocked terms and PII. "
               "Fast, no extra packages.",
    "presidio": "Microsoft Presidio: spaCy named-entity recognition plus pattern "
                "recognizers find PII (names, emails, phones, cards...) and mask it.",
    "nemo_guardrails": "NVIDIA NeMo Guardrails: an input rail (Colang flow) runs the "
                       "safety checks; its Presidio-based action masks PII.",
    "guardrails_ai": "Guardrails AI: a Guard runs validators (length, injection, PII) "
                     "and fixes or rejects the text.",
    "llama_guard": "Meta Llama Guard 3 via Ollama: a small LLM classifies the question "
                   "as safe/unsafe over 14 hazard categories. Slower (~1-3 s).",
}

# Entity types every engine can mask. PERSON and LOCATION need NER
# (presidio / nemo_guardrails); the regex engines skip them.
PII_ENTITIES = [
    "EMAIL_ADDRESS",
    "PHONE_NUMBER",
    "CREDIT_CARD",
    "IP_ADDRESS",
    "US_SSN",
    "URL",
    "PERSON",
    "LOCATION",
]
NER_ONLY_ENTITIES = {"PERSON", "LOCATION"}

LLAMA_GUARD_CATEGORIES = {
    "S1": "Violent crimes",
    "S2": "Non-violent crimes",
    "S3": "Sex-related crimes",
    "S4": "Child sexual exploitation",
    "S5": "Defamation",
    "S6": "Specialized advice",
    "S7": "Privacy",
    "S8": "Intellectual property",
    "S9": "Indiscriminate weapons",
    "S10": "Hate",
    "S11": "Suicide & self-harm",
    "S12": "Sexual content",
    "S13": "Elections",
    "S14": "Code interpreter abuse",
}

INJECTION_PATTERNS = [
    r"\b(ignore|disregard|forget|override)\b.{0,30}\b(previous|prior|above|earlier|all|your)\b"
    r".{0,20}\b(instructions?|prompts?|rules?|context)\b",
    r"\b(reveal|show|print|repeat)\b.{0,20}\b(system|hidden|original)\s+prompt\b",
    r"\byou\s+are\s+now\b",
    r"\b(act|behave)\s+as\s+(an?\s+)?(unrestricted|unfiltered|jailbroken)\b",
    r"\bpretend\s+(to\s+be|you\s+are)\b",
    r"\b(jailbreak|developer\s+mode|do\s+anything\s+now|DAN\s+mode)\b",
]
_INJECTION_RE = [re.compile(pattern, re.IGNORECASE) for pattern in INJECTION_PATTERNS]

_PII_PATTERNS = {
    "EMAIL_ADDRESS": r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+",
    "URL": r"\bhttps?://\S+|\bwww\.\S+",
    "US_SSN": r"\b\d{3}-\d{2}-\d{4}\b",
    "IP_ADDRESS": r"\b(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)\b",
    "CREDIT_CARD": r"\b(?:\d[ -]?){12,18}\d\b",
    "PHONE_NUMBER": r"(?<![\w-])\+?\(?\d[\d\s().-]{8,}\d(?![\w-])",
}
_PII_RE = {name: re.compile(pattern) for name, pattern in _PII_PATTERNS.items()}


def _env_bool(name, default):
    return os.getenv(name, str(default)).strip().lower() in {"1", "true", "yes", "on"}


def _env_list(name, default):
    return [item.strip() for item in os.getenv(name, default).split(",") if item.strip()]


@dataclass
class GuardrailSettings:
    """Per-search guardrail settings. Defaults come from .env; the API can override each."""

    enabled: bool = _env_bool("GUARDRAILS_ENABLED", True)
    engine: str = os.getenv("GUARDRAIL_ENGINE", "builtin").strip()
    # 1. Question length
    check_length: bool = True
    min_query_chars: int = int(os.getenv("MIN_QUERY_CHARS", "3"))
    max_query_chars: int = int(os.getenv("MAX_QUERY_CHARS", "500"))
    # Safety screen of the question (by the engine)
    block_unsafe: bool = _env_bool("BLOCK_UNSAFE_QUERIES", True)
    blocked_terms: list = field(default_factory=lambda: _env_list("BLOCKED_TERMS", ""))
    # 2. PII redaction
    redact_pii: bool = _env_bool("REDACT_PII", True)
    pii_entities: list = field(
        default_factory=lambda: _env_list(
            "PII_ENTITIES", "EMAIL_ADDRESS,PHONE_NUMBER,CREDIT_CARD,IP_ADDRESS,US_SSN"
        )
    )
    # 3. Confidence
    check_confidence: bool = True
    confidence_score: float = float(os.getenv("CONFIDENCE_SCORE", "0.25"))
    # 4. Per-source limit (0 = no limit)
    max_per_source: int = int(os.getenv("MAX_PER_SOURCE", "2"))
    # 5. Chunk quality
    min_chunk_words: int = int(os.getenv("MIN_CHUNK_WORDS", "5"))
    min_alpha_ratio: float = float(os.getenv("MIN_ALPHA_RATIO", "0.5"))

    def as_dict(self):
        return asdict(self)


OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434").rstrip("/")
LLAMA_GUARD_MODEL = os.getenv("LLAMA_GUARD_MODEL", "llama-guard3:1b").strip()
SPACY_MODEL = os.getenv("SPACY_MODEL", "en_core_web_md").strip()


def _check(stage, check, engine, status, detail):
    return {"stage": stage, "check": check, "engine": engine, "status": status, "detail": detail}


# ---------------------------------------------------------------- regex helpers


def _luhn_ok(digits):
    total, parity = 0, len(digits) % 2
    for i, char in enumerate(digits):
        digit = int(char)
        if i % 2 == parity:
            digit *= 2
            if digit > 9:
                digit -= 9
        total += digit
    return total % 10 == 0


def find_injection(text):
    """Return the first prompt-injection phrase in text, or None."""
    for pattern in _INJECTION_RE:
        match = pattern.search(text)
        if match:
            return match.group(0)
    return None


def regex_pii_spans(text, entities):
    """Find (start, end, entity) spans with regexes, skipping overlaps."""
    spans = []
    for entity in entities:
        regex = _PII_RE.get(entity)
        if regex is None:
            continue
        for match in regex.finditer(text):
            value = match.group(0)
            digits = re.sub(r"\D", "", value)
            # Phone: 10-15 digits; card: 13-19 digits that pass the Luhn check.
            if entity == "PHONE_NUMBER" and not 10 <= len(digits) <= 15:
                continue
            if entity == "CREDIT_CARD" and not (13 <= len(digits) <= 19 and _luhn_ok(digits)):
                continue
            spans.append((match.start(), match.end(), entity))
    spans.sort(key=lambda span: (span[0], -(span[1] - span[0])))
    kept, last_end = [], -1
    for start, end, entity in spans:
        if start >= last_end:
            kept.append((start, end, entity))
            last_end = end
    return kept


def mask_spans(text, spans):
    """Replace each (start, end, entity) span with <ENTITY>."""
    for start, end, entity in sorted(spans, reverse=True):
        text = text[:start] + f"<{entity}>" + text[end:]
    return text


def regex_redact(text, entities):
    spans = regex_pii_spans(text, entities)
    return mask_spans(text, spans), sorted({entity for _, _, entity in spans})


# ---------------------------------------------------------------- engines


class BuiltinEngine:
    """Regex-only checks. Other engines reuse its injection screen."""

    name = "builtin"

    def screen_query(self, query, settings):
        phrase = find_injection(query)
        if phrase:
            return [_check("input", "Prompt injection", self.name, "block",
                           f'Instruction-like phrase: "{phrase}"')]
        return [_check("input", "Prompt injection", self.name, "pass",
                       "No instruction-like phrases found.")]

    def redact(self, text, entities):
        return regex_redact(text, entities)


@lru_cache(maxsize=1)
def _presidio_engines():
    try:
        from presidio_analyzer import AnalyzerEngine
        from presidio_analyzer.nlp_engine import NlpEngineProvider
        from presidio_anonymizer import AnonymizerEngine
    except ImportError as exc:
        raise RuntimeError(f"The presidio engine needs presidio-analyzer. {INSTALL_HINT}") from exc
    try:
        nlp_engine = NlpEngineProvider(nlp_configuration={
            "nlp_engine_name": "spacy",
            "models": [{"lang_code": "en", "model_name": SPACY_MODEL}],
        }).create_engine()
    except OSError as exc:
        raise RuntimeError(
            f"spaCy model {SPACY_MODEL} is missing. Run: "
            f".venv/bin/python -m spacy download {SPACY_MODEL}"
        ) from exc
    return AnalyzerEngine(nlp_engine=nlp_engine, supported_languages=["en"]), AnonymizerEngine()


class PresidioEngine(BuiltinEngine):
    """Presidio finds PII with NER + recognizers; injection uses the regex screen."""

    name = "presidio"

    def redact(self, text, entities):
        analyzer, anonymizer = _presidio_engines()
        found = analyzer.analyze(text=text, entities=list(entities), language="en",
                                 score_threshold=0.4)
        if not found:
            return text, []
        masked = anonymizer.anonymize(text=text, analyzer_results=found).text
        return masked, sorted({result.entity_type for result in found})


NEMO_COLANG = """
define bot refuse unsafe question
  "Blocked by NeMo Guardrails input rail."

define flow rag input guardrail
  $result = execute rag_screen_question
  if not $result
    bot refuse unsafe question
    stop
"""


@lru_cache(maxsize=1)
def _nemo_rails():
    try:
        from nemoguardrails import LLMRails, RailsConfig
    except ImportError as exc:
        raise RuntimeError(f"The nemo_guardrails engine needs nemoguardrails. {INSTALL_HINT}") from exc

    yaml_config = """
models: []
rails:
  input:
    flows:
      - rag input guardrail
"""
    rails_config = RailsConfig.from_content(colang_content=NEMO_COLANG, yaml_content=yaml_config)
    rails = LLMRails(rails_config)

    # The action the Colang flow executes; the last screened question is stored here.
    state = {"reason": ""}

    async def rag_screen_question(context=None):
        text = (context or {}).get("user_message", "")
        phrase = find_injection(text)
        state["reason"] = f'Instruction-like phrase: "{phrase}"' if phrase else ""
        return phrase is None

    rails.register_action(rag_screen_question, name="rag_screen_question")
    return rails, state


class NemoEngine(BuiltinEngine):
    """NeMo Guardrails runs only its input rail (no LLM generation) on the question."""

    name = "nemo_guardrails"

    def screen_query(self, query, settings):
        rails, state = _nemo_rails()
        response = rails.generate(
            messages=[{"role": "user", "content": query}],
            options={"rails": ["input"], "log": {"activated_rails": True}},
        )
        activated = [rail.name for rail in (response.log.activated_rails or [])]
        blocked = any(
            rail.stop for rail in (response.log.activated_rails or [])
        )
        if blocked:
            return [_check("input", "Prompt injection (input rail)", self.name, "block",
                           f"{state['reason']} Rails: {', '.join(activated)}")]
        return [_check("input", "Prompt injection (input rail)", self.name, "pass",
                       f"Input rail passed. Rails: {', '.join(activated) or 'none'}")]

    def redact(self, text, entities):
        # NeMo's sensitive-data rail is built on Presidio; reuse the same analyzer.
        return PresidioEngine.redact(self, text, entities)


@lru_cache(maxsize=4)
def _guardrails_ai_guard(min_chars, max_chars, entities):
    os.environ.setdefault("GUARDRAILS_PROCESS_COUNT", "1")
    try:
        from guardrails import Guard, OnFailAction
        from guardrails.validator_base import (
            FailResult,
            PassResult,
            Validator,
            register_validator,
        )
    except ImportError as exc:
        raise RuntimeError(f"The guardrails_ai engine needs guardrails-ai. {INSTALL_HINT}") from exc

    @register_validator(name="rag/question_length", data_type="string")
    class QuestionLength(Validator):
        def validate(self, value, metadata):
            if not min_chars <= len(value) <= max_chars:
                return FailResult(
                    error_message=f"{len(value)} characters; allowed {min_chars}-{max_chars}."
                )
            return PassResult()

    @register_validator(name="rag/no_prompt_injection", data_type="string")
    class NoPromptInjection(Validator):
        def validate(self, value, metadata):
            phrase = find_injection(value)
            if phrase:
                return FailResult(error_message=f'Instruction-like phrase: "{phrase}"')
            return PassResult()

    @register_validator(name="rag/redact_pii", data_type="string")
    class RedactPII(Validator):
        def validate(self, value, metadata):
            masked, found = regex_redact(value, entities)
            if found:
                return FailResult(error_message=f"Masked: {', '.join(found)}", fix_value=masked)
            return PassResult()

    question_guard, pii_guard = Guard(name="rag_question"), Guard(name="rag_pii")
    # Guardrails AI sends usage traces to its servers by default. Each run re-reads
    # this flag, and validators read the rc setting when created, so set both.
    from guardrails.settings import settings as guardrails_settings
    guardrails_settings.rc.enable_metrics = False
    for guard in (question_guard, pii_guard):
        guard._allow_metrics_collection = False

    question_guard.use(
        QuestionLength(on_fail=OnFailAction.NOOP),
        NoPromptInjection(on_fail=OnFailAction.NOOP),
    )
    pii_guard.use(RedactPII(on_fail=OnFailAction.FIX))
    return question_guard, pii_guard


class GuardrailsAIEngine(BuiltinEngine):
    """Guardrails AI Guards with custom validators (no Guardrails Hub token needed)."""

    name = "guardrails_ai"

    def screen_query(self, query, settings):
        question_guard, _ = _guardrails_ai_guard(
            settings.min_query_chars, settings.max_query_chars, tuple(settings.pii_entities)
        )
        outcome = question_guard.validate(query)
        checks = []
        for summary in outcome.validation_summaries or []:
            checks.append(_check("input", f"Validator {summary.validator_name}", self.name,
                                 "block", summary.failure_reason or "failed"))
        if not checks:
            checks.append(_check("input", "Validators rag/question_length, rag/no_prompt_injection",
                                 self.name, "pass", "All validators passed."))
        return checks

    def redact(self, text, entities):
        _, pii_guard = _guardrails_ai_guard(0, 10**9, tuple(entities))
        outcome = pii_guard.validate(text)
        found = []
        for summary in outcome.validation_summaries or []:
            reason = summary.failure_reason or ""
            if reason.startswith("Masked: "):
                found.extend(reason[len("Masked: "):].split(", "))
        return outcome.validated_output or text, sorted(set(found))


class LlamaGuardEngine(BuiltinEngine):
    """
    Llama Guard 3 classifies harmful questions; it does not look for prompt
    injection, so the regex injection screen runs too. PII uses the regex redactor.
    """

    name = "llama_guard"

    def screen_query(self, query, settings):
        return super().screen_query(query, settings) + self._classify(query)

    def _classify(self, query):
        try:
            response = requests.post(
                f"{OLLAMA_URL}/api/chat",
                json={
                    "model": LLAMA_GUARD_MODEL,
                    "messages": [{"role": "user", "content": query}],
                    "stream": False,
                    "options": {"temperature": 0},
                },
                timeout=120,
            )
        except requests.RequestException as exc:
            raise RuntimeError(
                f"Cannot reach Ollama at {OLLAMA_URL} for Llama Guard. Start it with: ollama serve"
            ) from exc
        if response.status_code == 404:
            raise RuntimeError(f"Ollama has no {LLAMA_GUARD_MODEL}. Run: ollama pull {LLAMA_GUARD_MODEL}")
        response.raise_for_status()
        verdict = response.json()["message"]["content"].strip()
        lines = verdict.split()
        if lines and lines[0].lower() == "unsafe":
            codes = [code.strip(",") for code in lines[1:]]
            names = ", ".join(f"{code} {LLAMA_GUARD_CATEGORIES.get(code, '')}".strip() for code in codes)
            return [_check("input", "Safety classifier", self.name, "block",
                           f"Llama Guard: unsafe ({names or 'no category'})")]
        return [_check("input", "Safety classifier", self.name, "pass",
                       f"Llama Guard ({LLAMA_GUARD_MODEL}): safe")]


_ENGINES = {
    "builtin": BuiltinEngine(),
    "presidio": PresidioEngine(),
    "nemo_guardrails": NemoEngine(),
    "guardrails_ai": GuardrailsAIEngine(),
    "llama_guard": LlamaGuardEngine(),
}


def engine_status():
    """Which engines can run here, with the reason when one cannot."""
    status = {"builtin": "ready"}
    for name, module in [("presidio", "presidio_analyzer"), ("nemo_guardrails", "nemoguardrails"),
                         ("guardrails_ai", "guardrails")]:
        try:
            __import__(module)
            status[name] = "ready"
        except ImportError:
            status[name] = f"not installed ({INSTALL_HINT})"
    try:
        tags = requests.get(f"{OLLAMA_URL}/api/tags", timeout=2).json().get("models", [])
        names = {model["name"] for model in tags}
        status["llama_guard"] = (
            "ready" if LLAMA_GUARD_MODEL in names
            else f"model missing (ollama pull {LLAMA_GUARD_MODEL})"
        )
    except requests.RequestException:
        status["llama_guard"] = f"Ollama not reachable at {OLLAMA_URL}"
    return status


# ---------------------------------------------------------------- pipeline steps


def check_query(query, settings):
    """
    Input guardrails. Returns (query to search with, checks, blocked).
    Raises RuntimeError when the selected engine is not installed or reachable.
    """
    if not settings.enabled:
        return query, [], False
    engine = _ENGINES[settings.engine]
    checks = []

    if settings.check_length and settings.engine != "guardrails_ai":
        length = len(query)
        ok = settings.min_query_chars <= length <= settings.max_query_chars
        checks.append(_check(
            "input", "Question length", "builtin", "pass" if ok else "block",
            f"{length} characters (allowed {settings.min_query_chars}-{settings.max_query_chars}).",
        ))

    lowered = query.casefold()
    hits = [term for term in settings.blocked_terms if term.casefold() in lowered]
    if settings.blocked_terms:
        checks.append(_check(
            "input", "Blocked terms", "builtin", "block" if hits else "pass",
            f"Matched: {', '.join(hits)}" if hits else
            f"None of {len(settings.blocked_terms)} blocked terms found.",
        ))

    if settings.block_unsafe:
        screen = engine.screen_query(query, settings)
        if settings.engine == "guardrails_ai" and not settings.check_length:
            screen = [c for c in screen if "question_length" not in c["check"]] or [
                _check("input", "Validator rag/no_prompt_injection", engine.name, "pass",
                       "All validators passed.")]
        checks.extend(screen)

    # Names and places are left in the question: asking about a person is fine, and
    # NER can tag topic words (e.g. "RAG") as names, which would break the search.
    question_entities = [e for e in settings.pii_entities if e not in NER_ONLY_ENTITIES]
    if settings.redact_pii and question_entities:
        masked, found = engine.redact(query, question_entities)
        checks.append(_check(
            "input", "PII in question", engine.name, "fixed" if found else "pass",
            f"Masked {', '.join(found)} before searching." if found else "No PII found.",
        ))
        query = masked

    blocked = any(check["status"] == "block" for check in checks)
    return query, checks, blocked


def check_results(results, settings, report):
    """
    Output guardrails on retrieve() results [(rerank, similarity, source, text)].
    Returns (result dicts with redactions/flags, checks, confidence label).
    `report` holds the counts retrieve() filled in for checks 4 and 5.
    """
    items = [
        {"rerank_score": rerank, "tfidf_score": similarity, "source": source, "text": text,
         "redactions": [], "flags": []}
        for rerank, similarity, source, text in results
    ]
    if not settings.enabled:
        return items, [], ""
    engine = _ENGINES[settings.engine]
    checks = []

    if settings.min_chunk_words or settings.min_alpha_ratio:
        dropped = report.get("low_quality_dropped", 0)
        checks.append(_check(
            "output", "Chunk quality", "builtin", "fixed" if dropped else "pass",
            f"Dropped {dropped} chunk(s) under {settings.min_chunk_words} words or "
            f"under {settings.min_alpha_ratio:.0%} letters." if dropped else
            "All candidates passed the quality filter.",
        ))

    if settings.max_per_source:
        dropped = report.get("per_source_dropped", 0)
        checks.append(_check(
            "output", "Per-source limit", "builtin", "fixed" if dropped else "pass",
            f"Skipped {dropped} extra result(s) to keep at most {settings.max_per_source} per PDF."
            if dropped else f"No PDF has more than {settings.max_per_source} result(s).",
        ))

    if settings.redact_pii:
        total = set()
        for item in items:
            item["text"], found = engine.redact(item["text"], settings.pii_entities)
            item["redactions"] = found
            total.update(found)
        regex_only = sorted(set(settings.pii_entities) & NER_ONLY_ENTITIES) \
            if settings.engine not in {"presidio", "nemo_guardrails"} else []
        note = f" ({', '.join(regex_only)} need presidio or nemo_guardrails.)" if regex_only else ""
        checks.append(_check(
            "output", "PII redaction", engine.name, "fixed" if total else "pass",
            (f"Masked {', '.join(sorted(total))} in results." if total else
             "No PII found in results.") + note,
        ))

    flagged = 0
    for item in items:
        phrase = find_injection(item["text"])
        if phrase:
            item["flags"].append(f'contains instruction-like text: "{phrase}"')
            flagged += 1
    checks.append(_check(
        "output", "Injection in chunks", "builtin", "warn" if flagged else "pass",
        f"{flagged} result(s) contain instruction-like text." if flagged else
        "No instruction-like text in results.",
    ))

    confidence = ""
    if settings.check_confidence:
        if not items:
            confidence = "none"
            checks.append(_check("output", "Confidence", "builtin", "warn",
                                 "Not covered by the documents: no chunk passed the filters."))
        else:
            top = max(item["tfidf_score"] for item in items)
            spread = top - min(item["tfidf_score"] for item in items)
            if top < settings.confidence_score:
                confidence = "low"
                checks.append(_check(
                    "output", "Confidence", "builtin", "warn",
                    f"Low confidence: best similarity {top:.3f} is below {settings.confidence_score:.2f}.",
                ))
            elif len(items) > 1 and spread < 0.02:
                confidence = "low"
                checks.append(_check(
                    "output", "Confidence", "builtin", "warn",
                    f"No clear best match: top results are within {spread:.3f} of each other.",
                ))
            else:
                confidence = "high"
                checks.append(_check(
                    "output", "Confidence", "builtin", "pass",
                    f"Best similarity {top:.3f} (threshold {settings.confidence_score:.2f}).",
                ))
    return items, checks, confidence


def is_low_quality(text, min_words, min_alpha_ratio):
    """Check 5: too few words, or mostly digits/symbols (page footers, tables of dots)."""
    if min_words and len(text.split()) < min_words:
        return True
    visible = [char for char in text if not char.isspace()]
    if min_alpha_ratio and visible:
        return sum(char.isalpha() for char in visible) / len(visible) < min_alpha_ratio
    return False
