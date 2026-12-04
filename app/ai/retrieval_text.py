"""Lightweight, LLM-free text analysis for Tanya DORA retrieval.

Everything here runs on the CPU with the standard library: Indonesian/English
stopwords, a light affix stemmer, a bilingual data-science synonym table,
typo correction against the indexed vocabulary, and a feature-based reranker.
None of it calls a language model.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import difflib
import math
import re
from collections.abc import Callable, Iterable, Mapping, Sequence

_TOKEN_PATTERN = re.compile(r"[^\W_]+", flags=re.UNICODE)

STOPWORDS = frozenset(
    """
    ada adalah adanya agar akan aku anda apa apakah apa-apa atau ataupun bagaimana
    bagaimanakah bagi bahwa banyak beberapa begitu belum berapa bila bisa boleh
    buat bukan cara caranya dalam dan dapat dari daripada demikian dengan di dia
    dong engkau gimana guna hal hanya harus ia ialah ini itu jadi jangan jelaskan
    jika juga kah kalau kami kamu kan karena ke kenapa kepada ketika kita lagi
    lah lain lalu maka mana masih mau melalui mengapa menjadi menurut mereka
    misal misalnya mohon nya oleh pada para per perlu pula pun saat saja sama
    sambil sampai sangat saya se sebagai sebelum sebuah secara sedang sehingga
    sejak semua seperti serta setelah siapa suatu sudah supaya tadi tentang
    terhadap tersebut tetapi tolong untuk yaitu yakni yang dgn yg utk tdk gak ga
    nggak aja sih deh kok tuh nih dong ya iya sendiri bisakah dapatkah ingin pengen
    tahu cuma hanyalah
    a about an and are as at be been but by can could did do does for from how i
    in into is it its me my of on or please should so than that the their them
    then there these this to was we what when where which who why will with
    would you your explain tell
    """.split()
)

# Each group is a set of interchangeable phrasings (Indonesian and English).
_SYNONYM_GROUPS: tuple[tuple[str, ...], ...] = (
    ("missing value", "missing values", "nilai kosong", "nilai hilang", "data kosong", "data hilang", "nan"),
    ("outlier", "outliers", "pencilan", "nilai ekstrem", "nilai ekstrim", "extreme value", "extreme values", "anomali", "anomaly"),
    ("mean", "rata rata", "rerata", "average"),
    ("median", "nilai tengah"),
    ("modus", "mode"),
    ("korelasi", "correlation", "hubungan antar variabel"),
    ("regresi", "regression"),
    ("klasifikasi", "classification", "classifier"),
    ("clustering", "klaster", "cluster", "pengelompokan", "klasterisasi"),
    ("akurasi", "accuracy"),
    ("presisi", "precision"),
    ("recall", "sensitivitas", "sensitivity"),
    ("overfitting", "overfit", "kelebihan pencocokan"),
    ("underfitting", "underfit"),
    ("dataset", "kumpulan data", "data set"),
    ("fitur", "feature", "features", "variabel input"),
    ("target", "label", "variabel target"),
    ("normalisasi", "normalization", "scaling", "penskalaan", "standardisasi", "standardization"),
    ("uji hipotesis", "hypothesis test", "hypothesis testing", "pengujian hipotesis"),
    ("signifikansi", "significance", "p value", "nilai p"),
    ("distribusi", "distribution", "sebaran"),
    ("varians", "variance", "ragam"),
    ("simpangan baku", "standar deviasi", "standard deviation", "std"),
    ("penelitian", "riset", "research", "studi", "study"),
    ("celah penelitian", "research gap", "kesenjangan penelitian", "gap penelitian"),
    ("kebaruan", "novelty", "novelti"),
    ("metodologi", "methodology", "metode penelitian", "research method"),
    ("sampel", "sample", "sampling", "pengambilan sampel"),
    ("populasi", "population"),
    ("data latih", "training data", "train set", "data training"),
    ("data uji", "test data", "test set", "data testing"),
    ("validasi silang", "cross validation", "crossvalidation", "k fold"),
    ("kebocoran data", "data leakage", "leakage"),
    ("pembelajaran mesin", "machine learning", "ml"),
    ("pembelajaran mendalam", "deep learning"),
    ("jaringan saraf", "neural network", "jaringan syaraf"),
    ("prapemrosesan", "preprocessing", "pra pemrosesan", "pembersihan data", "data cleaning"),
    ("visualisasi", "visualization", "grafik", "chart", "plot"),
    ("duplikat", "duplicate", "duplikasi", "data ganda"),
    ("deret waktu", "time series", "runtun waktu"),
    ("peramalan", "forecasting", "forecast", "prediksi waktu"),
    ("prediksi", "prediction", "predict"),
    ("statistik deskriptif", "descriptive statistics"),
    ("statistik inferensial", "inferential statistics"),
    ("interval kepercayaan", "confidence interval", "selang kepercayaan"),
    ("ukuran efek", "effect size"),
    ("rekayasa fitur", "feature engineering"),
    ("pemilihan fitur", "feature selection", "seleksi fitur"),
    ("kepentingan fitur", "feature importance"),
    ("matriks kebingungan", "confusion matrix"),
    ("hiperparameter", "hyperparameter", "tuning"),
    ("kelas tidak seimbang", "imbalanced", "class imbalance", "ketidakseimbangan kelas"),
    ("reduksi dimensi", "dimensionality reduction", "pca"),
    ("pemrosesan bahasa alami", "natural language processing", "nlp"),
    ("visi komputer", "computer vision"),
    ("basis data", "database"),
    ("tinjauan pustaka", "literature review", "kajian pustaka"),
    ("penulisan ilmiah", "scientific writing", "karya ilmiah"),
    ("pelatihan", "latih", "melatih", "dilatih", "training", "train", "trained"),
    ("fine tuning", "finetuning", "fine tune", "finetune", "penyetelan model"),
    ("evaluasi", "evaluation", "evaluate", "penilaian", "benchmark"),
    ("versi", "version", "versioning", "pemversian"),
    ("impor", "import", "unggah", "upload", "memasukkan dokumen"),
    ("instalasi", "install", "installation", "pasang", "memasang"),
    ("galat", "error", "kesalahan", "gagal", "failed", "failure", "troubleshooting"),
    ("pengaturan", "konfigurasi", "configuration", "config", "settings", "setting"),
    ("dokumen", "document", "documents", "berkas", "file"),
    ("sumber", "source", "sources", "rujukan", "referensi", "reference", "citation", "sitasi"),
    ("pencarian", "search", "cari", "mencari", "retrieval"),
    ("ringkasan", "summary", "rangkuman", "ikhtisar", "rangkum", "merangkum", "ringkas", "overview"),
    ("laporan", "report", "reporting"),
    ("akurat", "accurate", "tepat"),
)

_ID_PARTICLES = ("lah", "kah", "tah", "pun")
_ID_POSSESSIVES = ("nya", "ku", "mu")
_ID_SUFFIXES = ("kan", "an", "i")
_ID_PREFIXES = (
    "memper", "menge", "meng", "meny", "mem", "men", "me",
    "penge", "peng", "peny", "pem", "pen", "pe",
    "diper", "di", "ter", "ber", "be", "ke", "se",
)
_EN_SUFFIXES = ("ations", "ation", "ings", "ing", "ness", "ies", "ed", "es", "ly", "s")
_MIN_STEM = 3


def tokenize(text: str) -> list[str]:
    """Lower-cased word tokens; hyphenated words are split."""
    return _TOKEN_PATTERN.findall(str(text or "").casefold())


def stem(token: str) -> str:
    """Light, conservative Indonesian + English affix stripping.

    It is not a full Nazief-Adriani stemmer; it only needs to make inflected
    forms ("pengujian", "menguji", "diuji") collide often enough for ranking.
    """
    word = str(token or "").casefold()
    if len(word) <= 4 or word.isdigit():
        return word
    for suffix in _EN_SUFFIXES:
        if word.endswith(suffix) and len(word) - len(suffix) >= 4 and word.isascii():
            candidate = word[: -len(suffix)]
            if suffix == "ies":
                candidate += "y"
            if suffix in {"s", "es"} and candidate.endswith(("s", "u", "i")):
                break
            word = candidate
            break
    for group in (_ID_PARTICLES, _ID_POSSESSIVES):
        for suffix in group:
            if word.endswith(suffix) and len(word) - len(suffix) >= _MIN_STEM + 1:
                word = word[: -len(suffix)]
                break
    for prefix in _ID_PREFIXES:
        if word.startswith(prefix) and len(word) - len(prefix) >= _MIN_STEM:
            rest = word[len(prefix):]
            # Restore the nasal-assimilated initial consonant (menulis -> tulis, memakai -> pakai).
            if prefix in {"meny", "peny"}:
                rest = "s" + rest
            elif prefix in {"men", "pen"} and rest[:1] in {"a", "i", "u", "e", "o"}:
                rest = "t" + rest
            elif prefix in {"mem", "pem"} and rest[:1] in {"a", "i", "u", "e", "o"}:
                rest = "p" + rest
            word = rest
            break
    for suffix in _ID_SUFFIXES:
        minimum = _MIN_STEM + 1 if suffix == "i" else _MIN_STEM
        if word.endswith(suffix) and len(word) - len(suffix) >= minimum:
            word = word[: -len(suffix)]
            break
    return word


def _normalize_phrase(text: str) -> str:
    return " ".join(tokenize(text))


_PHRASE_TO_GROUP: dict[str, int] = {}
for _index, _group in enumerate(_SYNONYM_GROUPS):
    for _phrase in _group:
        _PHRASE_TO_GROUP[_normalize_phrase(_phrase)] = _index
_MAX_PHRASE_WORDS = max(len(phrase.split()) for phrase in _PHRASE_TO_GROUP)


@dataclass(slots=True)
class QueryConcept:
    """One thing the user asked about, with every accepted surface form."""

    label: str
    variants: set[str] = field(default_factory=set)
    stems: set[str] = field(default_factory=set)
    phrases: set[str] = field(default_factory=set)
    weight: float = 1.0


@dataclass(slots=True)
class AnalyzedQuery:
    original: str
    concepts: list[QueryConcept]
    corrections: dict[str, str]

    @property
    def is_empty(self) -> bool:
        return not self.concepts

    def fts_expression(self) -> str:
        """FTS5 MATCH expression: every variant OR-ed, stems as prefix queries."""
        parts: list[str] = []
        seen: set[str] = set()

        def add(item: str) -> None:
            if item and item not in seen:
                seen.add(item)
                parts.append(item)

        for concept in self.concepts:
            for variant in sorted(concept.variants):
                add(_quote(variant))
            for phrase in sorted(concept.phrases):
                add(_quote(phrase))
            for stem_value in sorted(concept.stems):
                # Prefix queries only for suffix-stripped stems; prefix-stripped
                # stems ("design" -> "sign") would over-match in FTS.
                if len(stem_value) >= 4 and any(
                    variant.startswith(stem_value) for variant in concept.variants
                ):
                    add(f"{_quote(stem_value)}*")
        return " OR ".join(parts)

    def all_terms(self) -> set[str]:
        terms: set[str] = set()
        for concept in self.concepts:
            terms |= concept.variants
        return terms


def _quote(term: str) -> str:
    return '"' + term.replace('"', '""') + '"'


def analyze_query(
    query: str,
    *,
    vocabulary_lookup: Callable[[str], Mapping[str, int]] | None = None,
) -> AnalyzedQuery:
    """Turn a question into weighted concepts with synonyms and typo fixes.

    ``vocabulary_lookup(first_letter)`` returns ``{term: document_count}`` for
    indexed terms starting with that letter. When given, terms absent from the
    index are corrected to the closest indexed spelling.
    """
    tokens = tokenize(query)
    concepts: list[QueryConcept] = []
    corrections: dict[str, str] = {}
    used_groups: set[int] = set()
    consumed = [False] * len(tokens)

    # Multi-word synonym phrases first (longest match wins).
    for size in range(min(_MAX_PHRASE_WORDS, len(tokens)), 0, -1):
        for start in range(0, len(tokens) - size + 1):
            if any(consumed[start : start + size]):
                continue
            phrase = " ".join(tokens[start : start + size])
            group = _PHRASE_TO_GROUP.get(phrase)
            if group is None or group in used_groups:
                continue
            if size == 1 and phrase in STOPWORDS:
                continue
            used_groups.add(group)
            for index in range(start, start + size):
                consumed[index] = True
            concepts.append(_concept_from_group(phrase, group))

    vocab_cache: dict[str, Mapping[str, int]] = {}
    for index, token in enumerate(tokens):
        if consumed[index] or token in STOPWORDS:
            continue
        if len(token) < 2 and not token.isdigit():
            continue
        variants = {token}
        if vocabulary_lookup is not None and len(token) >= 4 and not token.isdigit():
            letter = token[0]
            if letter not in vocab_cache:
                try:
                    vocab_cache[letter] = vocabulary_lookup(letter) or {}
                except Exception:
                    vocab_cache[letter] = {}
            vocabulary = vocab_cache[letter]
            if vocabulary and token not in vocabulary and not any(
                term.startswith(stem(token)) for term in _bounded(vocabulary, stem(token))
            ):
                fixed = _closest_term(token, vocabulary)
                if fixed:
                    corrections[token] = fixed
                    variants.add(fixed)
        concept = QueryConcept(label=token, variants=variants)
        concept.stems = {stem(item) for item in variants}
        # A single token may itself be a synonym entry (e.g. "akurasi").
        group = _PHRASE_TO_GROUP.get(token)
        if group is not None and group not in used_groups:
            used_groups.add(group)
            expanded = _concept_from_group(token, group)
            expanded.variants |= variants
            expanded.stems |= concept.stems
            concept = expanded
        if any(existing.label == concept.label for existing in concepts):
            continue
        concepts.append(concept)

    if not concepts:
        # Everything was a stopword ("apa itu?"): fall back to raw tokens so
        # the search still behaves like the original keyword search.
        for token in dict.fromkeys(tokens):
            concepts.append(QueryConcept(label=token, variants={token}, stems={stem(token)}))
    return AnalyzedQuery(original=str(query or ""), concepts=concepts, corrections=corrections)


def _bounded(vocabulary: Mapping[str, int], prefix: str) -> Iterable[str]:
    if len(prefix) < 4:
        return ()
    return (term for term in vocabulary if term.startswith(prefix))


def _closest_term(token: str, vocabulary: Mapping[str, int]) -> str | None:
    candidates = [
        term for term in vocabulary
        if abs(len(term) - len(token)) <= 2 and term.isalpha() == token.isalpha()
    ]
    if not candidates:
        return None
    cutoff = 0.84 if len(token) <= 6 else 0.8
    matches = difflib.get_close_matches(token, candidates, n=3, cutoff=cutoff)
    if not matches:
        return None
    # Prefer the most common spelling among close matches.
    return max(matches, key=lambda term: (difflib.SequenceMatcher(None, token, term).ratio(), vocabulary.get(term, 0)))


def _concept_from_group(label: str, group: int) -> QueryConcept:
    concept = QueryConcept(label=label)
    for phrase in _SYNONYM_GROUPS[group]:
        normalized = _normalize_phrase(phrase)
        words = normalized.split()
        if len(words) == 1:
            concept.variants.add(normalized)
            concept.stems.add(stem(normalized))
        else:
            concept.phrases.add(normalized)
    concept.weight = 1.2
    return concept


@dataclass(frozen=True, slots=True)
class RerankFeatures:
    coverage: float
    proximity: float
    title: float
    phrase: float


def score_passage(
    query: AnalyzedQuery,
    text: str,
    title: str,
    idf: Mapping[str, float],
) -> RerankFeatures:
    """Score how well one chunk answers the analyzed query, without a model."""
    tokens = tokenize(text)
    stems = [stem(token) for token in tokens]
    token_set = set(tokens)
    stem_set = set(stems)
    normalized_text = " " + " ".join(tokens) + " "
    title_tokens = tokenize(title)
    title_stems = {stem(token) for token in title_tokens}
    title_text = " " + " ".join(title_tokens) + " "

    total_weight = 0.0
    matched_weight = 0.0
    title_weight = 0.0
    positions_by_concept: list[list[int]] = []
    for concept in query.concepts:
        concept_idf = max(
            (idf.get(variant, 1.0) for variant in concept.variants),
            default=1.0,
        )
        weight = concept.weight * concept_idf
        total_weight += weight
        hit = bool(concept.variants & token_set or concept.stems & stem_set) or any(
            f" {phrase} " in normalized_text for phrase in concept.phrases
        )
        if hit:
            matched_weight += weight
            positions = [
                index for index, (token, token_stem) in enumerate(zip(tokens, stems))
                if token in concept.variants or token_stem in concept.stems
            ]
            if positions:
                positions_by_concept.append(positions)
        if (concept.variants & set(title_tokens) or concept.stems & title_stems) or any(
            f" {phrase} " in title_text for phrase in concept.phrases
        ):
            title_weight += weight

    coverage = matched_weight / total_weight if total_weight else 0.0
    title_score = title_weight / total_weight if total_weight else 0.0
    proximity = _proximity(positions_by_concept)

    content_tokens = [token for token in tokenize(query.original) if token not in STOPWORDS]
    phrase = 0.0
    if len(content_tokens) >= 2:
        bigrams = [f" {a} {b} " for a, b in zip(content_tokens, content_tokens[1:])]
        phrase = sum(1 for bigram in bigrams if bigram in normalized_text) / len(bigrams)
    return RerankFeatures(coverage=coverage, proximity=proximity, title=title_score, phrase=phrase)


def _proximity(positions_by_concept: Sequence[Sequence[int]]) -> float:
    """1.0 when all matched concepts sit within a short window, decaying with distance."""
    if len(positions_by_concept) < 2:
        return 1.0 if positions_by_concept else 0.0
    events = sorted(
        (position, concept_index)
        for concept_index, positions in enumerate(positions_by_concept)
        for position in positions[:200]
    )
    needed = len(positions_by_concept)
    counts: dict[int, int] = {}
    covered = 0
    best = math.inf
    left = 0
    for right, (position, concept_index) in enumerate(events):
        counts[concept_index] = counts.get(concept_index, 0) + 1
        if counts[concept_index] == 1:
            covered += 1
        while covered == needed:
            best = min(best, position - events[left][0] + 1)
            left_concept = events[left][1]
            counts[left_concept] -= 1
            if counts[left_concept] == 0:
                covered -= 1
            left += 1
    if best is math.inf:
        return 0.0
    return min(1.0, (needed * 4) / max(best, needed))


def combine_scores(
    retrieval_score: float,
    features: RerankFeatures,
    *,
    verified: bool,
) -> float:
    """Weighted blend of first-stage rank and passage features (all in 0..1)."""
    return (
        0.35 * retrieval_score
        + 0.35 * features.coverage
        + 0.10 * features.proximity
        + 0.12 * features.title
        + 0.05 * features.phrase
        + (0.03 if verified else 0.0)
    )
