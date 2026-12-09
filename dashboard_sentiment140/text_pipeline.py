"""text_pipeline.py - Praproses teks yang SAMA dengan benchmark_job.py (Tabel 3.4 proposal).

Dipakai oleh train_export_model.py (melatih model) dan model_service.py (prediksi di dasbor)
supaya teks yang dilatih dan teks yang diprediksi diperlakukan identik.

Padanan dengan benchmark_job.py:
  clean_text()  <-> fungsi clean_text() (lower, buang URL, @mention/#hashtag, entitas HTML, non-huruf)
  tokenize()    <-> RegexTokenizer(pattern="\\W+", minTokenLength=2) + StopWordsRemover (daftar bawaan Spark)
"""
import re

# Daftar stopword bahasa Inggris bawaan Spark MLlib (StopWordsRemover), disalin dari
# mllib/src/main/resources/org/apache/spark/ml/feature/stopwords/english.txt
SPARK_STOPWORDS = frozenset((
    "i", "me", "my", "myself", "we", "our", "ours", "ourselves",
    "you", "your", "yours", "yourself", "yourselves", "he", "him", "his",
    "himself", "she", "her", "hers", "herself", "it", "its", "itself",
    "they", "them", "their", "theirs", "themselves", "what", "which", "who",
    "whom", "this", "that", "these", "those", "am", "is", "are",
    "was", "were", "be", "been", "being", "have", "has", "had",
    "having", "do", "does", "did", "doing", "a", "an", "the",
    "and", "but", "if", "or", "because", "as", "until", "while",
    "of", "at", "by", "for", "with", "about", "against", "between",
    "into", "through", "during", "before", "after", "above", "below", "to",
    "from", "up", "down", "in", "out", "on", "off", "over",
    "under", "again", "further", "then", "once", "here", "there", "when",
    "where", "why", "how", "all", "any", "both", "each", "few",
    "more", "most", "other", "some", "such", "no", "nor", "not",
    "only", "own", "same", "so", "than", "too", "very", "s",
    "t", "can", "will", "just", "don", "should", "now", "i'll",
    "you'll", "he'll", "she'll", "we'll", "they'll", "i'd", "you'd", "he'd",
    "she'd", "we'd", "they'd", "i'm", "you're", "he's", "she's", "it's",
    "we're", "they're", "i've", "we've", "you've", "they've", "isn't", "aren't",
    "wasn't", "weren't", "haven't", "hasn't", "hadn't", "don't", "doesn't", "didn't",
    "won't", "wouldn't", "shan't", "shouldn't", "mustn't", "can't", "couldn't", "cannot",
    "could", "here's", "how's", "let's", "ought", "that's", "there's", "what's",
    "when's", "where's", "who's", "why's", "would"
))

_URL = re.compile(r"http\S+|www\.\S+")
_MENTION_TAG = re.compile(r"@\w+|#\w+")
_ENTITY = re.compile(r"&[a-z]+;|&#\d+;")
_NON_ALPHA = re.compile(r"[^a-z\s]")
_SPACES = re.compile(r"\s+")
_SPLIT = re.compile(r"\W+")


def clean_text(text: str) -> str:
    t = str(text).lower()
    t = _URL.sub(" ", t)
    t = _MENTION_TAG.sub(" ", t)
    t = _ENTITY.sub(" ", t)
    t = _NON_ALPHA.sub(" ", t)
    return _SPACES.sub(" ", t).strip()


def tokens_from_clean(clean: str) -> list:
    return [w for w in _SPLIT.split(clean) if len(w) >= 2 and w not in SPARK_STOPWORDS]


def tokenize(text: str) -> list:
    """Teks mentah -> daftar token akhir (setelah bersih, tokenisasi, stopword)."""
    return tokens_from_clean(clean_text(text))


def analyze(text: str) -> list:
    """Analyzer untuk HashingVectorizer scikit-learn (menerima teks mentah)."""
    return tokenize(text)
