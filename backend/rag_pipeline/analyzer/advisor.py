"""
Recommends settings for each stage of the RAG flow from the user's own data.

No LLM and no third-party service: each stage measures *signals* from what the
earlier stages produced (the document's structure, the chunks, the vectors, the
eval scores), then ordered *rules* turn the signals into recommended values
with a reason. The first rule that matches wins.

Stage        Signals measured                                   Example rule
-----------  -------------------------------------------------  ---------------------------------------
chunking     source kind (pdf/docx/url), words, paragraphs and   URL with clean paragraphs -> paragraph_chunk
             their length, sentence length, share of short       PDF with many short lines/bullets -> recursive_chunk
             lines, bullets and headings                         under 400 words -> sentence_based_chunk
embedding    chunk count, words per chunk, share of tokens with  many codes/IDs -> char_ngram_tfidf
             digits, sentence-transformers installed             neural model installed -> sentence_transformer
evals        chunk count, short and duplicate chunks             always chunk stats + self-retrieval; K by size
guardrails   PII found in the chunks, instruction-like text,     emails/phones found -> redact them
             source kind, number of documents, chunk size        several documents -> max 2 results each
retrieval    score of a phrase against unrelated chunks          min score = noise mean + 1 std
             near-duplicates, embedding type, eval hit rate     near-duplicates -> mmr reranker

Each recommend_<stage>() returns:
    {"values": {field: value}, "reasons": [str], "signals": {label: value}, "notes": [str]}
"values" only uses fields and options that stage's form has.
"""

import importlib.util
import random
import re
import statistics

import numpy as np

from rag_pipeline.utils import guardrails

SHORT_LINE_WORDS = 6
BULLET_RE = re.compile(r"^\s*([•●▪◦\-\*–]|\d{1,2}[.)])\s+")


def _clamp(value, low, high):
    return max(low, min(high, value))


def _installed(module):
    return importlib.util.find_spec(module) is not None


# ---------------------------------------------------------------- document profile


def profile_document(text, kind):
    """Structure signals of one document, measured on its extracted text."""
    words = text.split()
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    paragraphs = [p for p in re.split(r"\n\s*\n", text) if p.strip()]
    sentences = [s for s in re.split(r"(?<=[.!?])\s+", " ".join(words)) if s.strip()]
    heading_like = [
        line for line in lines
        if len(line.split()) <= 8 and not line.endswith((".", ",", ";", ":"))
        and (line.istitle() or line.isupper())
    ]
    return {
        "kind": kind,
        "words": len(words),
        "lines": len(lines),
        "paragraphs": len(paragraphs),
        "avg_paragraph_words": round(len(words) / max(1, len(paragraphs)), 1),
        "avg_sentence_words": round(len(words) / max(1, len(sentences)), 1),
        "short_line_ratio": round(sum(len(l.split()) < SHORT_LINE_WORDS for l in lines) / max(1, len(lines)), 2),
        "bullet_ratio": round(sum(bool(BULLET_RE.match(l)) for l in lines) / max(1, len(lines)), 2),
        "heading_ratio": round(len(heading_like) / max(1, len(lines)), 2),
        "digit_token_ratio": round(sum(any(c.isdigit() for c in w) for w in words) / max(1, len(words)), 2),
    }


def _combined(profiles):
    """Word-weighted average of several documents' profiles; kind = most words."""
    total = sum(p["words"] for p in profiles) or 1
    merged = {key: round(sum(p[key] * p["words"] for p in profiles) / total, 2)
              for key in ("avg_paragraph_words", "avg_sentence_words", "short_line_ratio",
                          "bullet_ratio", "heading_ratio", "digit_token_ratio")}
    merged["words"] = sum(p["words"] for p in profiles)
    merged["paragraphs"] = sum(p["paragraphs"] for p in profiles)
    merged["kind"] = max(profiles, key=lambda p: p["words"])["kind"]
    merged["documents"] = len(profiles)
    return merged


# ---------------------------------------------------------------- abbreviations

# Common AI / tech abbreviations. One is used only when its long form appears in
# the document, so an expansion always points at words that can match.
GLOSSARY = {
    "genai": "generative ai",
    "llm": "large language model",
    "llms": "large language models",
    "rag": "retrieval augmented generation",
    "nlp": "natural language processing",
    "nlu": "natural language understanding",
    "ml": "machine learning",
    "dl": "deep learning",
    "ai": "artificial intelligence",
    "nn": "neural network",
    "cnn": "convolutional neural network",
    "rnn": "recurrent neural network",
    "gan": "generative adversarial network",
    "rlhf": "reinforcement learning from human feedback",
    "mcp": "model context protocol",
    "ocr": "optical character recognition",
    "api": "application programming interface",
    "kpi": "key performance indicator",
}


_WORD = r"[A-Za-z][A-Za-z0-9]*"


def _initials_match(abbr, words):
    """'RAG' matches ['Retrieval', 'Augmented', 'Generation']; a plural 's' is ignored."""
    letters = abbr.lower().rstrip("s") if len(abbr) > 2 else abbr.lower()
    return len(words) == len(letters) and all(w[0].lower() == c for w, c in zip(words, letters))


def find_abbreviations(text, vocabulary):
    """
    {abbreviation: (long form, "document" | "glossary")} for this document.
    Document: "Long Form (ABBR)" or "ABBR (Long Form)" where the initials match.
    Glossary: GLOSSARY entries whose long-form words all occur in the document.
    """
    found = {}
    flat = " ".join(text.split())
    for match in re.finditer(r"\(([A-Z][A-Za-z0-9]{1,9})\)", flat):
        abbr = match.group(1)
        before = re.findall(_WORD, flat[max(0, match.start() - 120): match.start()].replace("-", " "))
        size = len(abbr.lower().rstrip("s") if len(abbr) > 2 else abbr)
        words = before[-size:]
        if _initials_match(abbr, words):
            found[abbr.lower()] = (" ".join(words).lower(), "document")
    for match in re.finditer(r"\b([A-Z][A-Za-z0-9]{1,9})\s*\(([A-Za-z][A-Za-z -]{3,60})\)", flat):
        abbr, long_form = match.group(1), match.group(2)
        words = re.findall(_WORD, long_form.replace("-", " "))
        if _initials_match(abbr, words):
            found.setdefault(abbr.lower(), (" ".join(words).lower(), "document"))
    for abbr, long_form in GLOSSARY.items():
        words = [w for w in re.findall(r"[a-z0-9]+", long_form) if len(w) > 2]
        if abbr not in found and all(w in vocabulary for w in words):
            found[abbr] = (long_form, "glossary")
    return found


# ---------------------------------------------------------------- 1. source


def recommend_source(session, library):
    return {
        "values": {},
        "reasons": [
            "PDF and .docx files with real text work best; a scanned PDF (only images) "
            "has no text to search and needs OCR first.",
            "For a URL, use an article or documentation page; the page's menus and "
            "footers are dropped, but pages that load their text with JavaScript come back empty.",
            "Several related documents can be searched together; pick them from docs/.",
        ],
        "signals": {"PDFs in docs/": len(library)},
        "notes": [],
    }


# ---------------------------------------------------------------- 2. chunking


def recommend_chunking(session):
    p = _combined(session.data["profiles"])
    signals = {
        "Source type": p["kind"],
        "Documents": p["documents"],
        "Words": p["words"],
        "Paragraphs": p["paragraphs"],
        "Words per paragraph": p["avg_paragraph_words"],
        "Words per sentence": p["avg_sentence_words"],
        "Short lines (< 6 words)": f"{p['short_line_ratio']:.0%}",
        "Bullet lines": f"{p['bullet_ratio']:.0%}",
        "Heading-like lines": f"{p['heading_ratio']:.0%}",
    }
    # Aim for chunks of ~150 words: big enough for context, small enough to be precise.
    paragraphs_per_chunk = int(_clamp(round(150 / max(p["avg_paragraph_words"], 1)), 1, 5))
    words_per_chunk = int(_clamp(round(p["avg_paragraph_words"] * 2), 100, 200))

    if p["words"] < 400:
        values = {"method": "sentence_based_chunk", "size": 3, "overlap": 1}
        reasons = [f"The document is short ({p['words']} words): 3-sentence chunks keep each "
                   "result precise, and 1 sentence of overlap keeps ideas from being cut."]
    elif p["kind"] in ("html", "docx") and 20 <= p["avg_paragraph_words"] <= 250 and p["paragraphs"] >= 5:
        values = {"method": "paragraph_chunk", "size": paragraphs_per_chunk, "overlap": 0}
        source = "web page" if p["kind"] == "html" else "Word document"
        reasons = [f"This {source} has clean paragraphs ({p['paragraphs']} paragraphs, about "
                   f"{p['avg_paragraph_words']:.0f} words each): splitting on paragraphs keeps "
                   "each idea whole.",
                   f"{paragraphs_per_chunk} paragraph(s) per chunk gives roughly 150 words."]
    elif p["kind"] == "html":
        values = {"method": "recursive_chunk", "size": 150, "overlap": 25}
        reasons = ["Web page text has uneven blocks (captions, lists, short lines): recursive "
                   "chunking splits on paragraphs, then lines and sentences, only where needed."]
    elif p["short_line_ratio"] > 0.45 or p["bullet_ratio"] > 0.15:
        values = {"method": "recursive_chunk", "size": 120, "overlap": 20}
        reasons = [f"{p['short_line_ratio']:.0%} of the lines are short and {p['bullet_ratio']:.0%} "
                   "are bullets (tables, lists, CV or slide layout): fixed or sentence splits would "
                   "cut through them; recursive chunking follows the layout's breaks."]
    elif 10 <= p["avg_sentence_words"] <= 35 and p["heading_ratio"] < 0.05 and p["words"] > 3000:
        values = {"method": "semantic_chunk", "size": 10, "threshold": 0.1}
        reasons = ["Long flowing prose with few headings: semantic chunking starts a new chunk "
                   "where the topic changes, which headings would otherwise mark."]
    else:
        values = {"method": "recursive_chunk", "size": words_per_chunk,
                  "overlap": int(round(words_per_chunk * 0.15))}
        size_reason = (f"about two paragraphs of {p['avg_paragraph_words']:.0f} words"
                       if p["avg_paragraph_words"] * 2 <= 200 else
                       f"paragraphs are long ({p['avg_paragraph_words']:.0f} words), so they are split")
        reasons = [f"Mixed structure: recursive chunking with {words_per_chunk} words "
                   f"({size_reason}) and 15% overlap."]
    if "overlap" in values and values["overlap"] >= values["size"]:
        values["overlap"] = 0
    return {"values": values, "reasons": reasons, "signals": signals, "notes": []}


# ---------------------------------------------------------------- 3. embedding


def recommend_embedding(session):
    chunks = session.data["chunks"]
    p = _combined(session.data["profiles"])
    avg_words = statistics.mean(len(c.split()) for c in chunks)
    neural = _installed("sentence_transformers")
    signals = {
        "Chunks": len(chunks),
        "Words per chunk": round(avg_words, 1),
        "Tokens with digits (codes, IDs)": f"{p['digit_token_ratio']:.0%}",
        "sentence-transformers installed": "yes" if neural else "no",
    }
    if p["digit_token_ratio"] > 0.15:
        values = {"embedding": "char_ngram_tfidf", "char_n": 4, "sublinear_tf": True}
        reasons = [f"{p['digit_token_ratio']:.0%} of the words contain digits (codes, IDs, versions): "
                   "character n-grams match parts of them, which word models can't."]
    elif neural and len(chunks) <= 3000:
        values = {"embedding": "sentence_transformer",
                  "model_name": "sentence-transformers/all-MiniLM-L6-v2"}
        reasons = ["A neural model matches meaning, not just the same words (e.g. 'car' finds "
                   "'vehicle').",
                   f"{len(chunks)} chunks embed in seconds on a CPU with the small all-MiniLM-L6-v2 model."]
    elif len(chunks) >= 300:
        values = {"embedding": "lsa", "dimensions": int(_clamp(len(chunks) // 3, 20, 150)),
                  "stop_words": True, "ngram_max": 1, "sublinear_tf": avg_words > 150}
        reasons = [f"{len(chunks)} chunks are enough for LSA to learn topics, so related words can "
                   "match without a neural model."]
    else:
        values = {"embedding": "tfidf", "stop_words": True, "ngram_max": 1,
                  "sublinear_tf": avg_words > 150}
        reasons = ["Few chunks and no neural model installed: TF-IDF is fast and matches exact words well."]
        if avg_words > 150:
            reasons.append("Chunks are long, so sublinear TF stops repeated words from dominating.")
    notes = [] if neural else ["Install requirements-cross-encoder.txt to enable the neural "
                               "embedding and the cross-encoder reranker."]
    return {"values": values, "reasons": reasons, "signals": signals, "notes": notes}


# ---------------------------------------------------------------- vector store


def recommend_vector_store(session):
    vectors = session.data["vectors"]
    count, dim = vectors.shape
    megabytes = count * dim * 4 / 1e6
    signals = {"Vectors": count, "Dimensions": dim, "Memory as float32": f"{megabytes:.1f} MB",
               "FAISS installed": "yes" if _installed("faiss") else "no"}
    if count <= 10_000:
        values = {"index_type": "flat", "save": True}
        reasons = [f"{count} vectors: exact search compares the question with all of them in "
                   "about a millisecond, so there is no reason to trade accuracy for speed."]
    elif count <= 1_000_000:
        values = {"index_type": "hnsw", "hnsw_m": 32, "ef_search": 64, "save": True}
        reasons = [f"{count:,} vectors: an HNSW graph keeps searches fast with about 95-99% "
                   "of exact recall; check the recall it reports."]
    else:
        nlist = int(4 * count ** 0.5)
        values = {"index_type": "ivf", "nlist": nlist, "nprobe": max(1, nlist // 16), "save": True}
        reasons = [f"{count:,} vectors: IVF clusters keep memory and search time low at this size."]
    reasons.append("Saving writes the index and its chunks to disk, so it can be reused or "
                   "inspected later.")
    notes = []
    if dim > 5000:
        notes.append(f"The vectors have {dim:,} dimensions (sparse TF-IDF stored densely): "
                     f"{megabytes:.0f} MB. A neural or LSA embedding is far smaller.")
    return {"values": values, "reasons": reasons, "signals": signals, "notes": notes}


# ---------------------------------------------------------------- 4. evals


def recommend_evals(session):
    chunks = session.data["chunks"]
    lengths = [len(c.split()) for c in chunks]
    short = sum(n < 20 for n in lengths) / len(lengths)
    duplicates = len(chunks) - len({" ".join(c.casefold().split()) for c in chunks})
    values = {"checks": ["chunk_stats", "self_retrieval"],
              "sample_size": int(_clamp(len(chunks), 5, 30)),
              "eval_k": 3 if len(chunks) < 100 else 5}
    reasons = ["Chunk statistics and self-retrieval need no test data and show whether the "
               "chunks and embedding work together.",
               f"Sample {values['sample_size']} chunks; count a hit within the top "
               f"{values['eval_k']} ({'small' if len(chunks) < 100 else 'large'} index)."]
    notes = []
    if short > 0.2:
        notes.append(f"{short:.0%} of chunks are under 20 words: results may lack context; "
                     "consider bigger chunks (Edit on Chunking).")
    if duplicates:
        notes.append(f"{duplicates} duplicate chunk(s): overlap may be too large.")
    notes.append("For a stronger check, add 3-5 questions you know the answers to "
                 "(custom_questions).")
    signals = {"Chunks": len(chunks), "Under 20 words": f"{short:.0%}", "Duplicates": duplicates}
    return {"values": values, "reasons": reasons, "signals": signals, "notes": notes}


# ---------------------------------------------------------------- similarity noise


def similarity_noise(session, samples=30):
    """
    Mean and spread of the score a question gets from chunks that are NOT about it.
    Pseudo-questions are 10-word phrases from random chunks, compared with every
    chunk except the one they came from and its neighbours (which overlap it).
    Short phrases model real questions better than whole chunks do.
    """
    chunks, vectors, embedder = session.data["chunks"], session.data["vectors"], session.data["embedder"]
    if len(chunks) < 4:
        return 0.0, 0.0
    rng = random.Random(0)
    sims = []
    for i in rng.sample(range(len(chunks)), min(samples, len(chunks))):
        words = chunks[i].split()
        middle = len(words) // 2
        vector = embedder.embed(" ".join(words[max(0, middle - 5): middle + 5]))
        if not np.any(vector):
            continue
        sims.extend(float(vectors[j] @ vector) for j in range(len(chunks)) if abs(j - i) > 1)
    if len(sims) < 2:
        return 0.0, 0.0
    return statistics.mean(sims), statistics.pstdev(sims)


def score_thresholds(session):
    """
    min score = noise + 1 std (filters out chance matches);
    confidence = noise + 2 std (the best match clearly stands out).
    Cached per index, since the evals, guardrails and retrieval stages all ask.
    """
    if "score_thresholds" not in session.data:
        mean, std = similarity_noise(session)
        min_score = round(_clamp(mean + std, 0.05, 0.4), 2)
        confidence = round(_clamp(mean + 2 * std, min_score + 0.05, 0.7), 2)
        session.data["score_thresholds"] = (min_score, confidence, mean, std)
    return session.data["score_thresholds"]


# ---------------------------------------------------------------- 5. guardrails


def recommend_guardrails(session):
    chunks = session.data["chunks"]
    text = "\n".join(chunks)
    found = sorted({entity for _, _, entity in guardrails.regex_pii_spans(
        text, ["EMAIL_ADDRESS", "PHONE_NUMBER", "CREDIT_CARD", "IP_ADDRESS", "US_SSN"])})
    injection = next((guardrails.find_injection(c) for c in chunks if guardrails.find_injection(c)), None)
    documents = len(session.data["documents"])
    kind = _combined(session.data["profiles"])["kind"]
    median_words = statistics.median(len(c.split()) for c in chunks)
    presidio = guardrails.engine_status().get("presidio") == "ready"
    _, confidence, _, _ = score_thresholds(session)

    values = {"enabled": True, "engine": "builtin", "check_length": True, "block_unsafe": True,
              "redact_pii": bool(found), "check_confidence": True,
              "confidence_score": confidence,
              "max_per_source": 2 if documents > 1 else 0,
              "min_chunk_words": 0 if median_words < 10 else 5}
    reasons = []
    if found:
        values["pii_entities"] = found
        reasons.append(f"The document contains {', '.join(found)}: mask them in results.")
        # An email address is the strongest sign of personal contact data (a CV, a
        # letter); phone-like numbers alone are often references or IDs.
        if presidio and "EMAIL_ADDRESS" in found:
            values["engine"] = "presidio"
            values["pii_entities"] = found + ["PERSON"]
            reasons.append("An email address suggests personal contact data (e.g. a CV): Presidio "
                           "can also mask people's names.")
    else:
        reasons.append("No emails, phone numbers or card numbers found: PII redaction is not needed.")
    if kind == "html":
        reasons.append("Web content is untrusted: keep the prompt-injection screen on.")
    if documents > 1:
        reasons.append(f"{documents} documents: at most 2 results each, so one can't fill the top K.")
    if values["min_chunk_words"] == 0:
        reasons.append(f"Chunks are short (median {median_words:.0f} words): the 5-word filter "
                       "would drop real content, so it is off.")
    reasons.append(f"Confidence threshold {confidence} = noise + 2 std: the best match must "
                   "clearly beat what unrelated chunks score (see the Retrieval stage).")
    notes = [f"A chunk contains instruction-like text: \"{injection}\". It will be flagged in "
             "results."] if injection else []
    signals = {"PII found": ", ".join(found) or "none", "Instruction-like text": "yes" if injection else "no",
               "Documents": documents, "Median words per chunk": median_words,
               "Presidio ready": "yes" if presidio else "no"}
    return {"values": values, "reasons": reasons, "signals": signals, "notes": notes}


# ---------------------------------------------------------------- 6. retrieval


def recommend_retrieval(session):
    vectors = session.data["vectors"]
    chunks = session.data["chunks"]
    embedding = session.params.get("embedding", {}).get("embedding", "tfidf")
    min_score, _, mean, std = score_thresholds(session)

    # Near-duplicates: chunks whose closest other chunk is almost identical.
    sample = vectors[: min(len(vectors), 400)]
    sims = sample @ sample.T
    np.fill_diagonal(sims, -1)
    near_duplicates = float(np.mean(sims.max(axis=1) > 0.9)) if len(sample) > 1 else 0.0
    hit_rate = (session.results.get("evals", {}).get("self_retrieval") or {}).get("hit_rate")
    neural = _installed("sentence_transformers")
    documents = len(session.data["documents"])

    values = {"min_score": min_score, "top_k": 5 if documents > 1 or len(chunks) > 200 else 3,
              "rerank_candidates": 20}
    reasons = [f"A question scores {mean:.2f} ± {std:.2f} against chunks that aren't about it "
               f"(measured with phrases from your chunks); min score {min_score} (noise + 1 std) "
               "drops those chance matches."]
    if near_duplicates > 0.1:
        values.update(reranker="mmr", mmr_lambda=0.7)
        reasons.append(f"{near_duplicates:.0%} of chunks have a near-copy: MMR returns varied chunks.")
    elif neural and len(chunks) <= 1000:
        values["reranker"] = "cross_encoder"
        reasons.append("The cross-encoder reads question and chunk together and orders the "
                       f"{values['rerank_candidates']} candidates most precisely; fast enough here.")
    else:
        values["reranker"] = "lexical"
        reasons.append("Lexical reranking puts chunks containing more of your words first.")
    best = session.data.get("best_settings")
    if best:
        values["search_mode"] = best["search_mode"]
        reasons.append(f"Compare settings (Evals) scored search mode {best['search_mode']} best "
                       "on your test questions.")
    elif embedding == "sentence_transformer" or session.data.get("abbreviations"):
        values.update(search_mode="hybrid", fusion="rrf", rrf_k=60)
        reasons.append("Hybrid search: the vector search matches meaning and BM25 catches exact "
                       "words (names, codes, abbreviations) the vectors miss; RRF fuses them "
                       "without tuning.")
    else:
        values["search_mode"] = "dense"
        reasons.append(f"{embedding} already scores exact words, so BM25 would add little: dense.")
    abbreviations = session.data.get("abbreviations") or {}
    if abbreviations:
        values["requery"] = "expand_abbreviations"
        examples = ", ".join(f"{k.upper()} = {v[0]}" for k, v in list(abbreviations.items())[:3])
        reasons.append(f"The document uses {len(abbreviations)} abbreviations ({examples}...): "
                       "expand_abbreviations adds the long form, so 'genai' also finds "
                       "'generative ai'.")
    elif embedding in ("tfidf", "bag_of_words", "lsa"):
        values["requery"] = "spell_fix"
        reasons.append(f"{embedding} matches exact words, so a typo finds nothing: spell_fix "
                       "corrects words to ones in the document.")
    else:
        values["requery"] = "none"
        reasons.append(f"{embedding} already tolerates typos and word forms: no rewrite needed.")
    notes = []
    if hit_rate is not None and hit_rate < 0.8:
        notes.append(f"Self-retrieval hit rate was {hit_rate:.0%}: results may be weak; "
                     "consider other chunking or embedding settings.")
    signals = {"Embedding": embedding, "Unrelated-chunk score (noise)": f"{mean:.2f} ± {std:.2f}",
               "Near-duplicate chunks": f"{near_duplicates:.0%}",
               "Self-retrieval hit rate": f"{hit_rate:.0%}" if hit_rate is not None else "not run",
               "Abbreviations known": len(session.data.get("abbreviations") or {}),
               "Documents": documents, "Cross-encoder available": "yes" if neural else "no"}
    return {"values": values, "reasons": reasons, "signals": signals, "notes": notes}
