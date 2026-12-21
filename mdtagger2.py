#!/usr/bin/env python3
"""
mdtagger2.py - Memex II, rebuilt around note-to-note similarity.

Finds notes in an Obsidian vault that are about the same thing, explains why,
and writes the result as plain Markdown that Obsidian's core features show
(Graph view, Backlinks, Properties, Bases). No community plugins and no
internet connection are needed once the model has been downloaded.

How it decides two notes are related
  1. Meaning: every note is split into passages and embedded with
     EmbeddingGemma (or any sentence-transformers model) on the CPU.
  2. Exact terms: BM25 keyword scoring, so acronyms and identifiers such as
     VLAN, OSPF or FTD still count.
  3. Your links: notes that already share links get a small boost
     (Adamic-Adar on the existing link graph).
  The three rankings are merged and only pairs above a similarity threshold
  (calibrated from your own existing links) are kept.

Output modes
  hub (default)   One hub note per shared idea, in a "Hubs" folder. Each hub
                  links the notes it connects and explains why: the shared
                  concept, the key terms both notes use, and the passage in
                  each note that matches best. Your own notes are not edited
                  unless you add --link-back.
  --direct        Writes suggested links straight into each note's properties
                  (related_suggested / related_stretch) for you to review.

Other actions
  --evaluate      Hides your existing links and measures how many each method
                  finds again. Writes nothing.
  --migrate       Removes the tag blocks written by the old MDTagger.py.
  --download ID   One-time model download (needs internet).

Run "python mdtagger2.py --help" for every option.
"""

from __future__ import annotations

import argparse
import hashlib
import math
import os
import re
import shutil
import sys
import tempfile
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

# --------------------------------------------------------------------------
# Constants
# --------------------------------------------------------------------------

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL_DIR = SCRIPT_DIR / "models" / "embeddinggemma-300m"
CACHE_DIR_NAME = ".mdtagger"
CACHE_VERSION = 2
FILE_EXTENSION = ".md"

# Markers written by the original MDTagger.py
OLD_TAG_START = "The following Tags have been added automatically"
OLD_TAG_END = "End of Automatic Tag Area"

# Properties this script owns (it rewrites them) ...
KEY_SUGGESTED = "related_suggested"
KEY_STRETCH = "related_stretch"
KEY_HUBS = "hubs"
# ... and properties you own (it only reads them)
KEY_ACCEPTED = "related"
KEY_REJECTED = "related_rejected"

HUB_FLAG = "mdtagger_hub"
REPORT_FLAG = "mdtagger_report"

UNLINKABLE_CHARS = set("[]|#^")
RRF_K = 60

WIKILINK_RE = re.compile(r"(!?)\[\[([^\]\|\n]*?)(\|[^\]\n]*)?\]\]")
MDLINK_RE = re.compile(r"(!?)\[([^\]\n]*)\]\(([^)\s]+)\)")
FRONTMATTER_RE = re.compile(r"\A---[ \t]*\n(.*?)(?:^|\n)(?:---|\.\.\.)[ \t]*(?:\n|\Z)", re.S)
FENCE_RE = re.compile(r"^([ \t]*)(```|~~~).*?^\1\2[^\n]*$", re.S | re.M)
URL_RE = re.compile(r"(?:https?|ftp)://\S+|www\.\S+")
TOKEN_PATTERN = r"(?u)\b\w[\w\-]*\w\b"


# Print a progress line
def log(msg: str = "") -> None:
    print(msg, flush=True)


# Print a warning to stderr
def warn(msg: str) -> None:
    print(f"WARNING: {msg}", file=sys.stderr, flush=True)


# Import a package, or exit with install instructions if it's missing
def need(module: str, pip_name: str | None = None):
    try:
        return __import__(module)
    except ImportError:
        sys.exit(f"Missing package '{pip_name or module}'. Install it with:\n"
                 f"  python -m pip install -r requirements-mdtagger2.txt")


# --------------------------------------------------------------------------
# Reading notes
# --------------------------------------------------------------------------

@dataclass
class Note:
    path: Path                 # absolute path
    rel: str                   # vault-relative path without .md, posix style
    title: str                 # file name without .md
    text: str                  # full text, "\n" newlines
    newline: str               # newline style to write back
    bom: bool
    fm_text: str | None        # raw frontmatter (without --- lines)
    fm: dict                   # parsed frontmatter ({} if none)
    fm_ok: bool                # frontmatter parsed cleanly
    body: str                  # text after frontmatter
    link_targets: list = field(default_factory=list)   # raw [[targets]] in body
    accepted: list = field(default_factory=list)       # raw targets in `related`
    rejected: list = field(default_factory=list)       # raw targets in `related_rejected`
    is_hub: bool = False
    is_report: bool = False
    clean: str = ""            # text for embedding / keyword ranking
    prose: str = ""            # same, with links removed (for naming hub concepts)
    passages: list = field(default_factory=list)


# Separate the YAML properties block from the note body
def split_frontmatter(text: str):
    m = FRONTMATTER_RE.match(text)
    if not m:
        return None, text
    return m.group(1), text[m.end():]


# Parse properties YAML; returns (dict, parsed_ok)
def parse_yaml(fm_text: str | None):
    yaml = need("yaml", "PyYAML")
    if fm_text is None or not fm_text.strip():
        return {}, True
    try:
        data = yaml.safe_load(fm_text)
    except yaml.YAMLError:
        return {}, False
    if data is None:
        return {}, True
    if not isinstance(data, dict):
        return {}, False
    return data, True


# Pull [[link]] targets out of a property value
def links_in_value(value) -> list[str]:
    found = []
    if isinstance(value, str):
        for m in WIKILINK_RE.finditer(value):
            found.append(m.group(2))
    elif isinstance(value, (list, tuple)):
        for v in value:
            found.extend(links_in_value(v))
    return found


# Load one Markdown file: text, newline style, properties, links
def read_note(path: Path, vault: Path) -> Note | None:
    try:
        data = path.read_bytes()
    except OSError as exc:
        warn(f"Could not read {path}: {exc}")
        return None
    bom = data.startswith(b"\xef\xbb\xbf")
    try:
        raw = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        warn(f"Skipping {path}: not valid UTF-8")
        return None
    crlf = raw.count("\r\n")
    newline = "\r\n" if crlf and crlf >= raw.count("\n") / 2 else "\n"
    text = raw.replace("\r\n", "\n")
    fm_text, body = split_frontmatter(text)
    fm, fm_ok = parse_yaml(fm_text)
    rel = path.relative_to(vault).with_suffix("").as_posix()
    note = Note(path=path, rel=rel, title=path.stem, text=text, newline=newline,
                bom=bom, fm_text=fm_text, fm=fm, fm_ok=fm_ok, body=body)
    note.is_hub = bool(fm.get(HUB_FLAG))
    note.is_report = bool(fm.get(REPORT_FLAG))
    body_no_code = FENCE_RE.sub("", body)
    for m in WIKILINK_RE.finditer(body_no_code):
        note.link_targets.append(m.group(2))
    for m in MDLINK_RE.finditer(body_no_code):
        target = m.group(3)
        if not re.match(r"^[a-z]+://", target, re.I):
            note.link_targets.append(target)
    note.accepted = links_in_value(fm.get(KEY_ACCEPTED))
    note.rejected = links_in_value(fm.get(KEY_REJECTED))
    return note


# List every .md file in the vault, skipping hidden and excluded folders
def iter_markdown(vault: Path, excludes: list[str]):
    excl = [e.strip("/").lower() for e in excludes if e.strip("/")]
    for root, dirs, files in os.walk(vault):
        dirs[:] = sorted(d for d in dirs if not d.startswith("."))
        rel_root = Path(root).relative_to(vault).as_posix().lower()
        if rel_root != "." and any(rel_root == e or rel_root.startswith(e + "/") for e in excl):
            dirs[:] = []
            continue
        for name in sorted(files):
            if name.startswith(".") or not name.lower().endswith(FILE_EXTENSION):
                continue
            yield Path(root) / name


# --------------------------------------------------------------------------
# Link resolution (mirrors how Obsidian resolves [[links]])
# --------------------------------------------------------------------------

class Resolver:
    # Index notes by path and name for link lookups
    def __init__(self, notes: list[Note]):
        self.by_rel = {n.rel.lower(): i for i, n in enumerate(notes)}
        self.by_name = defaultdict(list)
        for i, n in enumerate(notes):
            self.by_name[n.title.lower()].append(i)
        self.notes = notes

    # Turn a [[link]] target into a note, the way Obsidian does
    def resolve(self, target: str, source: Note | None = None) -> int | None:
        from urllib.parse import unquote
        t = unquote(target).strip()
        t = re.split(r"[#^]", t, maxsplit=1)[0].strip()
        if not t:
            return None
        if t.lower().endswith(FILE_EXTENSION):
            t = t[: -len(FILE_EXTENSION)]
        t = t.lstrip("./")
        key = t.lower()
        if key in self.by_rel:
            return self.by_rel[key]
        name = key.rsplit("/", 1)[-1]
        candidates = self.by_name.get(name, [])
        if "/" in key:
            candidates = [i for i in candidates if self.notes[i].rel.lower().endswith(key)]
        if not candidates:
            return None
        if len(candidates) == 1:
            return candidates[0]
        if source is not None:
            folder = source.rel.rsplit("/", 1)[0] if "/" in source.rel else ""
            same = [i for i in candidates
                    if (self.notes[i].rel.rsplit("/", 1)[0] if "/" in self.notes[i].rel else "") == folder]
            if same:
                return same[0]
        return min(candidates, key=lambda i: (len(self.notes[i].rel), self.notes[i].rel))

    # Shortest name that links unambiguously to a note
    def link_name(self, idx: int) -> str:
        n = self.notes[idx]
        if len(self.by_name[n.title.lower()]) == 1:
            return n.title
        return n.rel


# False if the note's name has characters Obsidian links can't use
def linkable(note: Note) -> bool:
    return not (set(note.title) & UNLINKABLE_CHARS)


# A [[link]] quoted for use in a YAML property
def yaml_link(name: str) -> str:
    return '"[[' + name.replace("\\", "\\\\").replace('"', '\\"') + ']]"'


# --------------------------------------------------------------------------
# Cleaning and passages
# --------------------------------------------------------------------------

# Remove the old MDTagger.py tag block from text
def strip_old_tag_block(text: str) -> str:
    lines = text.split("\n")
    starts = [i for i, l in enumerate(lines) if l.strip() == OLD_TAG_START]
    ends = [i for i, l in enumerate(lines) if l.strip() == OLD_TAG_END]
    if len(starts) == 1 and len(ends) == 1 and starts[0] < ends[0]:
        del lines[starts[0]: ends[0] + 1]
    lines = [l for l in lines if l.strip() not in (OLD_TAG_START, OLD_TAG_END)]
    return "\n".join(lines)


# Strip Markdown noise (code, URLs, link syntax) so only your writing is compared
def clean_body(body: str, strip_links: bool = False) -> str:
    text = strip_old_tag_block(body)
    text = FENCE_RE.sub("\n", text)
    text = re.sub(r"%%.*?%%", " ", text, flags=re.S)
    text = re.sub(r"<!--.*?-->", " ", text, flags=re.S)
    text = re.sub(r"!\[\[[^\]\n]*\]\]", " ", text)                  # embeds
    text = re.sub(r"!\[[^\]\n]*\]\([^)\n]*\)", " ", text)           # images

    # Replace a [[link]] with its visible text (or drop it when hiding links)
    def wiki(m):
        if strip_links:
            return " "
        label = m.group(3)
        if label:
            return label[1:]
        target = re.split(r"[#^]", m.group(2), maxsplit=1)[0]
        return target.rsplit("/", 1)[-1]

    text = WIKILINK_RE.sub(wiki, text)

    # Replace a [text](url) link with its text (or drop it when hiding links)
    def md(m):
        if strip_links and not re.match(r"^[a-z]+://", m.group(3), re.I):
            return " "
        return m.group(2)

    text = MDLINK_RE.sub(md, text)
    text = URL_RE.sub(" ", text)
    text = re.sub(r"^[ \t]*>\s?(\[![^\]]*\][+-]?)?", "", text, flags=re.M)  # quotes/callouts
    text = re.sub(r"^[ \t]*(?:[-*+]|\d+[.)])[ \t]+(?:\[[ xX]\][ \t]+)?", "", text, flags=re.M)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


# Split a paragraph into sentences
def split_sentences(paragraph: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])", paragraph)
    return [p.strip() for p in parts if p.strip()]


# Chop a note into passages of about N words, breaking at headings/paragraphs
def make_passages(clean: str, target_words: int) -> list[str]:
    blocks = []
    for block in re.split(r"\n\s*\n", clean):
        lines = block.split("\n")
        current = []
        for line in lines:                       # headings start a new block
            if re.match(r"^#{1,6}\s", line) and current:
                blocks.append("\n".join(current))
                current = []
            current.append(re.sub(r"^#{1,6}\s+", "", line))
        if current:
            blocks.append("\n".join(current))

    units = []
    for b in blocks:
        b = " ".join(b.split())
        if not b:
            continue
        if len(b.split()) > 2 * target_words:
            buf = []
            for s in split_sentences(b):
                buf.append(s)
                if sum(len(x.split()) for x in buf) >= target_words:
                    units.append(" ".join(buf))
                    buf = []
            if buf:
                units.append(" ".join(buf))
        else:
            units.append(b)

    passages, buf, count = [], [], 0
    for u in units:
        w = len(u.split())
        if buf and count + w > target_words:
            passages.append(" ".join(buf))
            buf, count = [], 0
        buf.append(u)
        count += w
    if buf:
        passages.append(" ".join(buf))
    if len(passages) > 1 and len(passages[-1].split()) < 12:   # fold a tiny tail back in
        passages[-2] = passages[-2] + " " + passages.pop()
    return passages


# --------------------------------------------------------------------------
# Embedding back-ends
# --------------------------------------------------------------------------

class SentenceTransformerEmbedder:
    # Load a local sentence-transformers model (EmbeddingGemma by default)
    def __init__(self, model_path: str, device: str | None, max_seq: int,
                 dims: int | None, bf16: bool, prompt_style: str, batch_size: int):
        need("torch")
        need("sentence_transformers", "sentence-transformers")
        import torch
        from sentence_transformers import SentenceTransformer

        path = Path(model_path)
        if not path.exists():
            sys.exit(
                f"Model folder not found: {path}\n"
                "Download it once while online (see README), for example:\n"
                "  python mdtagger2.py --download google/embeddinggemma-300m")
        self.model = SentenceTransformer(str(path), device=device, local_files_only=True,
                                         truncate_dim=dims or None)
        self.model.to(torch.bfloat16 if bf16 else torch.float32)
        self.model.max_seq_length = max_seq
        self.batch_size = batch_size
        if prompt_style == "auto":
            prompt_style = "gemma" if "embeddinggemma" in str(path).lower() else "plain"
        self.prompt_style = prompt_style
        self.signature = f"st|{path.name}|{prompt_style}|seq{max_seq}|dim{dims}|{'bf16' if bf16 else 'fp32'}"

    # Build the text sent to the model for one passage (adds the prompt)
    def format(self, title: str, passage: str) -> str:
        if self.prompt_style == "gemma":
            # EmbeddingGemma document prompt, with the real note title
            return f"title: {title} | text: {passage}"
        return f"{title}: {passage}"

    # Turn a batch of passages into normalized vectors
    def encode(self, texts: list[str]) -> np.ndarray:
        kwargs = dict(batch_size=self.batch_size, normalize_embeddings=True,
                      convert_to_numpy=True, show_progress_bar=False)
        try:
            vecs = self.model.encode(texts, prompt="", **kwargs)  # prompt already applied
        except TypeError:
            vecs = self.model.encode(texts, **kwargs)
        return np.asarray(vecs, dtype=np.float32)


class LSAEmbedder:
    """No-download fallback: TF-IDF + truncated SVD (latent semantic analysis)."""

    signature = "lsa"
    cacheable = False

    # Set up the no-model fallback
    def __init__(self, dims: int | None):
        need("sklearn", "scikit-learn")
        self.dims = dims or 256
        self.prompt_style = "plain"

    # Build the text sent to the model for one passage (adds the prompt)
    def format(self, title: str, passage: str) -> str:
        return f"{title}. {passage}"

    # No-model fallback: TF-IDF + SVD vectors for all passages at once
    def fit_encode(self, texts: list[str]) -> np.ndarray:
        from sklearn.decomposition import TruncatedSVD
        from sklearn.feature_extraction.text import TfidfVectorizer
        tfidf = TfidfVectorizer(token_pattern=TOKEN_PATTERN, stop_words="english",
                                sublinear_tf=True, ngram_range=(1, 2), min_df=1)
        X = tfidf.fit_transform(texts)
        k = max(2, min(self.dims, X.shape[0] - 1, X.shape[1] - 1))
        svd = TruncatedSVD(n_components=k, random_state=0)
        Z = svd.fit_transform(X)
        return normalize_rows(Z.astype(np.float32))


# Scale each row to length 1 (so dot product = cosine similarity)
def normalize_rows(M: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(M, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return M / norms


# --------------------------------------------------------------------------
# Embedding cache (so later runs only embed what changed)
# --------------------------------------------------------------------------

class EmbeddingCache:
    # Open the cache file for this model and settings
    def __init__(self, vault: Path, signature: str, enabled: bool = True):
        self.enabled = enabled
        self.dir = vault / CACHE_DIR_NAME
        tag = hashlib.sha256(f"{CACHE_VERSION}|{signature}".encode()).hexdigest()[:12]
        self.file = self.dir / f"embeddings-{tag}.npz"
        self.vectors: dict[str, np.ndarray] = {}
        self.dirty = False
        if enabled and self.file.exists():
            try:
                with np.load(self.file, allow_pickle=False) as data:
                    for k, v in zip(data["keys"], data["vecs"]):
                        self.vectors[str(k)] = v.astype(np.float32)
            except Exception as exc:  # corrupt cache: rebuild
                warn(f"Ignoring unreadable cache {self.file.name}: {exc}")
                self.vectors = {}

    # Fingerprint of a passage's text, used as its cache key
    @staticmethod
    def key(text: str) -> str:
        return hashlib.sha256(text.encode("utf-8")).hexdigest()[:32]

    # Write the cache to disk (optionally keeping only live passages)
    def save(self, keep: set[str] | None = None) -> None:
        if not self.enabled or not self.dirty and keep is None:
            return
        self.dir.mkdir(exist_ok=True)
        items = [(k, v) for k, v in self.vectors.items() if keep is None or k in keep]
        if not items:
            return
        keys = np.array([k for k, _ in items])
        vecs = np.stack([v for _, v in items]).astype(np.float16)
        fd, tmp = tempfile.mkstemp(dir=self.dir, prefix=".tmp-", suffix=".npz")
        os.close(fd)
        try:
            np.savez(tmp, keys=keys, vecs=vecs)
            os.replace(tmp, self.file)
        finally:
            if os.path.exists(tmp):
                os.remove(tmp)
        self.dirty = False


# Embed every passage (using the cache) within the time budget; returns note + passage vectors
def embed_corpus(notes: list[Note], embedder, cache: EmbeddingCache,
                 budget_s: float | None, started: float):
    """Embed every passage (breadth first) and return per-note vectors.

    Returns (note_vectors, passage_vectors) where note_vectors[i] is None for
    notes that could not be embedded within the time budget.
    """
    jobs = []           # (note_idx, passage_idx, text)
    for i, n in enumerate(notes):
        for p, passage in enumerate(n.passages):
            jobs.append((i, p, embedder.format(n.title, passage)))

    if isinstance(embedder, LSAEmbedder):
        vecs = embedder.fit_encode([t for _, _, t in jobs])
        lookup = {(i, p): vecs[k] for k, (i, p, _) in enumerate(jobs)}
    else:
        keys = {(i, p): EmbeddingCache.key(t) for i, p, t in jobs}
        missing = {}
        for i, p, t in jobs:
            k = keys[(i, p)]
            if k not in cache.vectors and k not in missing:
                missing[k] = (p, notes[i].rel, t)
        # Breadth first: every note's first passage, then every second passage ...
        order = sorted(missing.items(), key=lambda kv: (kv[1][0], kv[1][1]))
        total = len(order)
        cached = len(set(keys.values())) - total
        log(f"Passages: {len(jobs)} total, {cached} cached, {total} to embed")
        done, words_done = 0, 0
        total_words = sum(len(v[2].split()) for _, v in order)
        last_save = last_report = time.time()
        stopped_early = False
        chunk = 128
        try:
            for start in range(0, total, chunk):
                if budget_s is not None and time.time() - started > budget_s:
                    stopped_early = True
                    break
                batch = order[start: start + chunk]
                vecs = embedder.encode([v[2] for _, v in batch])
                for (k, v), vec in zip(batch, vecs):
                    cache.vectors[k] = vec
                    words_done += len(v[2].split())
                cache.dirty = True
                done += len(batch)
                now = time.time()
                if now - last_report > 10 or done == total:
                    rate = words_done / max(now - started, 1e-6)
                    eta = (total_words - words_done) / rate if rate else 0
                    log(f"  embedded {done}/{total} passages "
                        f"({now - started:.0f}s elapsed, ~{eta / 60:.1f} min left)")
                    last_report = now
                if now - last_save > 60:
                    cache.save()
                    last_save = now
        except KeyboardInterrupt:
            cache.save()
            sys.exit("\nInterrupted. Progress was saved; run again to continue.")
        cache.save()
        if stopped_early:
            warn(f"Time budget reached after {done}/{total} new passages. Progress is "
                 "saved; run again to embed the rest. Notes without any embedded "
                 "passage are left out of this run.")
        lookup = {ip: cache.vectors[k] for ip, k in keys.items() if k in cache.vectors}

    note_vecs, passage_vecs = [], []
    for i, n in enumerate(notes):
        pv, weights = [], []
        for p, passage in enumerate(n.passages):
            v = lookup.get((i, p))
            if v is not None:
                pv.append(v)
                weights.append(math.sqrt(len(passage.split())))
        if pv:
            P = normalize_rows(np.stack(pv))
            w = np.array(weights, dtype=np.float32)[:, None]
            note_vecs.append(normalize_rows((P * w).sum(0, keepdims=True))[0])
            passage_vecs.append(P)
        else:
            note_vecs.append(None)
            passage_vecs.append(None)
    return note_vecs, passage_vecs


# --------------------------------------------------------------------------
# Ranking: BM25, embeddings, link graph
# --------------------------------------------------------------------------

# Keyword ranking: top-k most similar notes per note by BM25
def bm25_topk(texts: list[str], k: int, k1: float = 1.2, b: float = 0.75):
    from sklearn.feature_extraction.text import CountVectorizer
    n = len(texts)
    cv = CountVectorizer(token_pattern=TOKEN_PATTERN, stop_words="english",
                         max_df=0.5 if n >= 20 else 1.0)
    try:
        X = cv.fit_transform(texts).tocsr().astype(np.float32)
    except ValueError:            # empty vocabulary
        return [[] for _ in range(n)]
    df = np.bincount(X.indices, minlength=X.shape[1])
    idf = np.log(1 + (n - df + 0.5) / (df + 0.5)).astype(np.float32)
    dl = np.asarray(X.sum(axis=1)).ravel()
    avgdl = dl.mean() if dl.mean() > 0 else 1.0
    W = X.copy()
    rows = np.repeat(np.arange(n), np.diff(W.indptr))
    tf = W.data
    W.data = idf[W.indices] * tf * (k1 + 1) / (tf + k1 * (1 - b + b * dl[rows] / avgdl))
    Q = X.copy()
    Q.data[:] = 1.0
    Wt = W.T.tocsc()
    result = []
    for s in range(0, n, 512):
        S = (Q[s: s + 512] @ Wt).toarray()
        for r in range(S.shape[0]):
            S[r, s + r] = -np.inf
        result.extend(top_indices(S, k))
    return result


# Indices of the k highest scores in each row
def top_indices(S: np.ndarray, k: int):
    k = min(k, S.shape[1] - 1)
    if k <= 0:
        return [[] for _ in range(S.shape[0])]
    out = []
    part = np.argpartition(-S, k - 1, axis=1)[:, :k]
    for r in range(S.shape[0]):
        idx = part[r]
        idx = idx[np.argsort(-S[r, idx], kind="stable")]
        out.append([int(j) for j in idx if np.isfinite(S[r, j]) and S[r, j] > 0])
    return out


# Meaning ranking: top-k most similar notes per note by cosine similarity
def embedding_topk(E: np.ndarray, k: int):
    n = E.shape[0]
    result = []
    for s in range(0, n, 1024):
        S = E[s: s + 1024] @ E.T
        for r in range(S.shape[0]):
            S[r, s + r] = -np.inf
        k_eff = min(k, n - 1)
        part = np.argpartition(-S, k_eff - 1, axis=1)[:, :k_eff]
        for r in range(S.shape[0]):
            idx = part[r]
            idx = idx[np.argsort(-S[r, idx], kind="stable")]
            result.append([int(j) for j in idx])
    return result


# Graph of your existing links (body links + 'related' property)
def build_graph(notes: list[Note], resolver: Resolver, corpus: set[int],
                hub_pairs: set | None = None):
    nx = need("networkx")
    G = nx.Graph()
    G.add_nodes_from(corpus)
    for i in corpus:
        n = notes[i]
        for t in n.link_targets + n.accepted:
            j = resolver.resolve(t, n)
            if j is not None and j != i and j in corpus:
                G.add_edge(i, j)
    return G


# Link-graph score: how many uncommon neighbours two notes share
def adamic_adar(G, i: int, candidates: list[int]) -> dict[int, float]:
    nx = need("networkx")
    pairs = [(i, j) for j in candidates if j in G and i in G]
    if not pairs or G.degree(i) == 0:
        return {}
    return {v: s for _, v, s in nx.adamic_adar_index(G, pairs) if s > 0}


# Merge keyword, meaning and graph rankings into one score (reciprocal-rank fusion)
def fuse(i: int, emb_list, bm_list, aa_scores, graph_weight: float):
    scores = defaultdict(float)
    for r, j in enumerate(emb_list):
        scores[j] += 1.0 / (RRF_K + r + 1)
    for r, j in enumerate(bm_list):
        scores[j] += 1.0 / (RRF_K + r + 1)
    if aa_scores and graph_weight > 0:
        for r, (j, _) in enumerate(sorted(aa_scores.items(), key=lambda kv: -kv[1])):
            if j in scores:
                scores[j] += graph_weight / (RRF_K + r + 1)
    scores.pop(i, None)
    return scores


# --------------------------------------------------------------------------
# Explaining a connection: shared concept, shared terms, best passages
# --------------------------------------------------------------------------

# Words too generic to name a connection (on top of standard English stopwords)
GENERIC_WORDS = {
    "note", "notes", "text", "test", "see", "related", "also", "use", "used", "using",
    "like", "just", "new", "good", "make", "need", "needs", "way", "thing", "things",
    "really", "lot", "want", "know", "think", "time", "day", "today", "todo", "etc",
}


# Split text into 1-3 word phrases that never cross punctuation or stopwords
def phrase_analyzer(text: str) -> list[str]:
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
    stop = ENGLISH_STOP_WORDS | GENERIC_WORDS
    out = []
    for segment in re.split(r"[.,;:!?()\[\]{}\"“”'‘’/|\n]+", text.lower()):
        run = []
        for tok in re.findall(TOKEN_PATTERN, segment) + [None]:
            if tok is None or tok in stop:
                for size in (1, 2, 3):
                    out.extend(" ".join(run[k:k + size]) for k in range(len(run) - size + 1))
                run = []
            else:
                run.append(tok)
    return out


class PhraseIndex:
    # Count 1-3 word phrases in every note, weighted by rarity
    def __init__(self, texts: list[str]):
        from sklearn.feature_extraction.text import CountVectorizer
        n = len(texts)
        self.ok = True
        try:
            cv = CountVectorizer(analyzer=phrase_analyzer, min_df=2 if n >= 10 else 1,
                                 max_df=0.3 if n >= 20 else 1.0)
            X = cv.fit_transform(texts).tocsr().astype(np.float32)
        except ValueError:
            self.ok = False
            return
        X.data = 1 + np.log(X.data)
        df = np.bincount(X.indices, minlength=X.shape[1])
        self.idf = np.log((1 + n) / (1 + df)) + 1
        self.X = X
        self.vocab = np.array(cv.get_feature_names_out())
        self.ngram = np.array([t.count(" ") + 1 for t in self.vocab])
        self.numeric = np.array([bool(re.fullmatch(r"[\d\-\s]+", t)) for t in self.vocab])

    # Phrases both notes use, scored by how distinctive they are
    def shared(self, i: int, j: int, top: int = 8):
        if not self.ok:
            return []
        a, b = self.X[i], self.X[j]
        common = np.intersect1d(a.indices, b.indices)
        if common.size == 0:
            return []
        wa = dict(zip(a.indices, a.data))
        wb = dict(zip(b.indices, b.data))
        scored = []
        for c in common:
            if self.numeric[c]:
                continue
            s = self.idf[c] * min(wa[c], wb[c]) * (1 + 0.3 * (self.ngram[c] - 1))
            scored.append((s, self.vocab[c]))
        scored.sort(key=lambda x: (-x[0], x[1]))
        return scored[:top]


# Pick the phrase that names a connection, plus a few supporting terms
def choose_concept(scored):
    if not scored:
        return None, []
    best_s, best = scored[0]
    for s, phrase in scored[1:]:     # prefer a longer phrase that contains it
        if best in phrase.split(" ") or best in phrase:
            if len(phrase) > len(best) and s >= 0.6 * best_s:
                best_s, best = s, phrase
    terms = []
    for _, phrase in scored:
        if phrase == best or phrase in best or any(phrase in t for t in terms):
            continue
        terms.append(phrase)
        if len(terms) == 4:
            break
    return best, terms


# Use the casing found in your notes (e.g. 'bgp' -> 'BGP')
def display_case(phrase: str, raw_texts: list[str]) -> str:
    words = phrase.split()
    pattern = re.compile(r"\b" + r"[\s\-]+".join(re.escape(w) for w in words) + r"\b", re.I)
    forms = Counter()
    for t in raw_texts:
        for m in pattern.finditer(t):
            forms[" ".join(m.group(0).split())] += 1
    if forms:
        form = forms.most_common(1)[0][0]
        if form.islower():
            form = form[0].upper() + form[1:]
        return form
    return phrase[:1].upper() + phrase[1:]


# Escape characters so quoted text can't create links, tags or formatting
def escape_md(text: str) -> str:
    text = text.replace("\\", "\\\\")
    text = re.sub(r"([\[\]|`*_<>=~%$])", r"\\\1", text)
    text = re.sub(r"(^|\s)#(?=\w)", r"\1\\#", text)
    return text


# Short excerpt of a passage centred on a shared term
def snippet(passage: str, terms: list[str], width: int = 240) -> str:
    text = " ".join(passage.split())
    pos = -1
    for term in terms:
        m = re.search(r"\b" + r"\W+".join(re.escape(w) for w in term.split()) + r"\b", text, re.I)
        if m:
            pos = m.start()
            break
    if len(text) <= width:
        out = text
    else:
        start = max(0, pos - width // 3) if pos >= 0 else 0
        out = text[start: start + width]
        if start > 0:
            out = "…" + out.split(" ", 1)[-1]
        if start + width < len(text):
            out = out.rsplit(" ", 1)[0] + "…"
    return escape_md(out)


# Find the passage in each note that best matches the other note
def best_passages(PA, PB):
    if PA is None or PB is None:
        return 0, 0, 0.0
    S = PA @ PB.T
    a, b = np.unravel_index(int(np.argmax(S)), S.shape)
    return int(a), int(b), float(S[a, b])


# --------------------------------------------------------------------------
# Writing files safely
# --------------------------------------------------------------------------

# Default permissions for new files
def current_umask() -> int:
    mask = os.umask(0)
    os.umask(mask)
    return mask


# Safely write a file only if it changed, keeping its permissions
def write_atomic(path: Path, text: str, newline: str = "\n", bom: bool = False,
                 dry_run: bool = False) -> bool:
    """Write only if the content changed. Keeps permissions. Returns True if written."""
    data = text.replace("\n", newline).encode("utf-8")
    if bom:
        data = b"\xef\xbb\xbf" + data
    target = path.resolve() if path.exists() else path
    if target.exists() and target.read_bytes() == data:
        return False
    if dry_run:
        return True
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=target.parent, prefix=".mdtagger-", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        if target.exists():
            shutil.copymode(target, tmp)
        else:
            os.chmod(tmp, 0o666 & ~current_umask())
        os.replace(tmp, target)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
    return True


# Replace this script's property lists in a note; every other property untouched
def set_managed_keys(note: Note, updates: dict[str, list[str]]) -> str | None:
    """Return the note text with the given frontmatter list keys replaced.

    An empty list removes the key. Every other frontmatter line is kept
    exactly as written. Returns None if the note's frontmatter can't be
    edited safely.
    """
    if not note.fm_ok:
        return None
    lines = note.fm_text.split("\n") if note.fm_text is not None else []
    if lines and lines[-1] == "":
        lines = lines[:-1]
    keep, skipping = [], False
    key_re = re.compile(r"^(" + "|".join(re.escape(k) for k in updates) + r")\s*:")
    for line in lines:
        if key_re.match(line):
            skipping = True
            continue
        if skipping and (line.startswith((" ", "\t", "-")) or line.strip() == ""):
            continue
        skipping = False
        keep.append(line)
    for key, values in updates.items():
        if values:
            keep.append(f"{key}:")
            keep.extend(f"  - {yaml_link(v)}" for v in values)

    new_fm, ok = parse_yaml("\n".join(keep))
    if not ok:
        return None
    old_rest = {k: v for k, v in note.fm.items() if k not in updates}
    new_rest = {k: v for k, v in new_fm.items() if k not in updates}
    if old_rest != new_rest:          # never risk changing a property you wrote
        return None
    if not keep:                      # nothing left: drop the empty frontmatter
        return note.body if note.fm_text is not None else note.text
    return "---\n" + "\n".join(keep) + "\n---\n" + note.body


# --------------------------------------------------------------------------
# Main pipeline
# --------------------------------------------------------------------------

@dataclass
class Pair:
    a: int
    b: int
    score: float
    cosine: float
    stretch: bool = False


# Read the vault and prepare the notes to analyse
def load_vault(vault: Path, args):
    paths, seen = [], set()
    for p in iter_markdown(vault, args.exclude):
        real = p.resolve()
        if real in seen:              # symlinked duplicate of a note already read
            continue
        seen.add(real)
        paths.append(p)
    notes = [n for n in (read_note(p, vault) for p in paths) if n is not None]
    resolver = Resolver(notes)
    corpus = []
    for i, n in enumerate(notes):
        if n.is_hub or n.is_report:
            continue
        n.clean = clean_body(n.body, strip_links=getattr(args, "_strip_links", False))
        if len(n.clean.split()) < args.min_words or not linkable(n):
            continue
        n.prose = clean_body(n.body, strip_links=True)
        n.passages = make_passages(n.clean, args.passage_words)
        if n.passages:
            corpus.append(i)
    return notes, resolver, corpus


# Load the chosen model (or the no-model fallback)
def make_embedder(args):
    if args.model == "lsa":
        return LSAEmbedder(args.dims)
    return SentenceTransformerEmbedder(args.model, args.device, args.max_seq,
                                       args.dims, args.bf16, args.prompt_style,
                                       args.batch_size)


# Embed notes and build the keyword and meaning rankings
def compute(notes, resolver, corpus, args, started):
    embedder = make_embedder(args)
    sub = [notes[i] for i in corpus]
    cache = EmbeddingCache(args.vault, embedder.signature,
                           enabled=getattr(embedder, "cacheable", True))
    budget_s = None if args.time_budget is None else args.time_budget * 60
    note_vecs, passage_vecs = embed_corpus(sub, embedder, cache, budget_s, started)
    keep = [k for k, v in enumerate(note_vecs) if v is not None]
    corpus = [corpus[k] for k in keep]
    E = np.stack([note_vecs[k] for k in keep]) if keep else np.zeros((0, 1), np.float32)
    P = [passage_vecs[k] for k in keep]
    # Prune cache to passages still in the vault (only after a complete pass)
    if getattr(embedder, "cacheable", True) and len(keep) == len(sub):
        live = {EmbeddingCache.key(embedder.format(n.title, p)) for n in sub for p in n.passages}
        if len(cache.vectors) > 1.5 * len(live):
            cache.save(keep=live)
    pos = {g: k for k, g in enumerate(corpus)}
    texts = [notes[g].title + " " + notes[g].clean for g in corpus]
    emb_lists = embedding_topk(E, args.candidates) if len(corpus) > 1 else [[] for _ in corpus]
    bm_lists = bm25_topk(texts, args.candidates) if len(corpus) > 1 else [[] for _ in corpus]
    return dict(corpus=corpus, pos=pos, E=E, P=P, texts=texts,
                emb=emb_lists, bm=bm_lists, embedder=embedder)


# Pick the similarity cut-off, from your existing links if possible
def calibrate_threshold(E, gold_pairs, emb_lists, args):
    if args.min_similarity is not None:
        return args.min_similarity, "set with --min-similarity"
    sims = [float(E[a] @ E[b]) for a, b in gold_pairs]
    if len(sims) >= 20:
        return float(np.percentile(sims, 25)), f"25th percentile of {len(sims)} existing links"
    cands = [float(E[i] @ E[j]) for i, lst in enumerate(emb_lists) for j in lst[:10]]
    if cands:
        return float(np.percentile(cands, 75)), "too few existing links; top quarter of candidates"
    return 0.0, "no data"


# All pairs of notes you've already linked
def gold_pairs_local(notes, resolver, corpus, pos):
    pairs = set()
    for g in corpus:
        n = notes[g]
        for t in n.link_targets + n.accepted:
            j = resolver.resolve(t, n)
            if j is not None and j != g and j in pos:
                a, b = sorted((pos[g], pos[j]))
                pairs.add((a, b))
    return pairs


# Pairs from hubs you marked accepted/rejected (never suggest again)
def hub_excluded_pairs(notes, resolver, pos):
    out = set()
    for n in notes:
        if not n.is_hub or str(n.fm.get("status", "suggested")).lower() == "suggested":
            continue
        for item in n.fm.get("pairs") or []:
            ends = [resolver.resolve(t) for t in links_in_value(item)]
            ends = [pos[e] for e in ends if e is not None and e in pos]
            if len(ends) == 2:
                out.add(tuple(sorted(ends)))
    return out


# Choose final connections per note (top-k + stretch), skipping existing/rejected ones
def select_pairs(notes, resolver, data, args):
    corpus, pos, E = data["corpus"], data["pos"], data["E"]
    n = len(corpus)
    G = build_graph(notes, resolver, set(corpus))
    gold = gold_pairs_local(notes, resolver, corpus, pos)
    threshold, why = calibrate_threshold(E, gold, data["emb"], args)

    excluded = set(gold) | hub_excluded_pairs(notes, resolver, pos)
    for g in corpus:
        for t in notes[g].rejected + notes[g].accepted:
            j = resolver.resolve(t, notes[g])
            if j is not None and j in pos:
                excluded.add(tuple(sorted((pos[g], pos[j]))))

    folder = [notes[g].rel.split("/", 1)[0] if "/" in notes[g].rel else "" for g in corpus]
    chosen: dict[tuple, Pair] = {}
    for i in range(n):
        g = corpus[i]
        cand_global = [corpus[j] for j in set(data["emb"][i]) | set(data["bm"][i])]
        aa = adamic_adar(G, g, cand_global)
        aa_local = {pos[k]: v for k, v in aa.items()}
        scores = fuse(i, data["emb"][i], data["bm"][i], aa_local, args.graph_weight)
        ranked = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))
        picked = 0
        rest = []
        for j, s in ranked:
            key = (min(i, j), max(i, j))
            if key in excluded:
                continue
            cos = float(E[i] @ E[j])
            if cos < threshold:
                continue
            if picked < args.top_k:
                if key not in chosen or chosen[key].score < s:
                    chosen[key] = Pair(key[0], key[1], s, cos)
                picked += 1
            else:
                rest.append((j, s, cos))
        if args.stretch:
            stretch = [(j, s, c) for j, s, c in rest if folder[j] != folder[i]]
            stretch.sort(key=lambda x: (-x[2], x[0]))
            for j, s, cos in stretch[: args.stretch]:
                key = (min(i, j), max(i, j))
                if key not in chosen:
                    chosen[key] = Pair(key[0], key[1], s, cos, stretch=True)
    pairs = sorted(chosen.values(), key=lambda p: (-p.score, p.a, p.b))
    return pairs, threshold, why


# For each connection: shared concept, shared terms, best-matching excerpts
def explain_pairs(notes, data, pairs):
    corpus = data["corpus"]
    phrases = PhraseIndex([notes[g].prose for g in corpus])
    explained = []
    for p in pairs:
        scored = phrases.shared(p.a, p.b)
        concept, terms = choose_concept(scored)
        na, nb = notes[corpus[p.a]], notes[corpus[p.b]]
        pa, pb, _ = best_passages(data["P"][p.a], data["P"][p.b])
        look_for = ([concept] if concept else []) + terms
        explained.append(dict(
            pair=p, concept=concept, terms=terms,
            snip_a=snippet(na.passages[pa], look_for) if na.passages else "",
            snip_b=snippet(nb.passages[pb], look_for) if nb.passages else ""))
    return explained


# Make a string safe to use as a file name
def safe_filename(name: str) -> str:
    name = re.sub(r'[\\/:*?"<>|\[\]#^]', " ", name)
    name = " ".join(name.split()).strip(" .")
    return name[:100] or "Hub"


# Markdown body of a hub note (why the notes connect)
def hub_body(display: str, members: list[str], sections: list[dict], resolver,
             notes, corpus) -> str:
    out = [f"# {display}", "",
           "> [!info] Auto-generated hub",
           f"> These notes are connected through the idea **{escape_md(display)}**. "
           "Set `status` to `accepted` to keep this hub as it is, or `rejected` so these "
           "connections are never suggested again.", "",
           "## Why these notes are connected", ""]
    for s in sections:
        p = s["pair"]
        a = resolver.link_name(corpus[p.a])
        b = resolver.link_name(corpus[p.b])
        out.append(f"### [[{a}]] ↔ [[{b}]]" + (" (stretch)" if p.stretch else ""))
        if s["concept"]:
            out.append(f"- **Shared idea:** {escape_md(s['concept'])}")
        out.append(f"- **Similarity in meaning:** {p.cosine:.2f}")
        if s["terms"]:
            out.append("- **Other shared terms:** " + ", ".join(escape_md(t) for t in s["terms"]))
        if not s["concept"]:
            out.append("- **Shared terms:** none. They use different words for similar ideas.")
        if s["snip_a"]:
            out.append(f"- **From [[{a}]]:** “{s['snip_a']}”")
        if s["snip_b"]:
            out.append(f"- **From [[{b}]]:** “{s['snip_b']}”")
        out.append("")
    out.append("## Notes in this hub")
    out.extend(f"- [[{m}]]" for m in members)
    return "\n".join(out) + "\n"


# Fold a concept into a longer one that contains all its words ("access" -> "access control policy")
def merge_subset_concepts(groups: dict) -> None:
    keys = [k for k in groups if not k.startswith("~")]
    for small in sorted(keys, key=lambda k: (len(k.split()), k)):
        words = set(small.split())
        bigger = [k for k in keys if k != small and k in groups and words < set(k.split())]
        if small in groups and bigger:
            target = max(bigger, key=lambda k: (len(groups[k]), -len(k), k))
            groups[target].extend(groups.pop(small))


# Hub mode: group connections by shared idea and write one hub note per idea
def write_hubs(notes, resolver, data, explained, args, stats):
    corpus = data["corpus"]
    hub_dir = args.vault / args.hub_folder
    groups: dict[str, list[dict]] = defaultdict(list)
    for e in explained:
        p = e["pair"]
        if e["concept"]:
            key = e["concept"]
        else:
            ta, tb = sorted((notes[corpus[p.a]].title, notes[corpus[p.b]].title))
            key = f"~{ta} and {tb}"
        groups[key].append(e)
    merge_subset_concepts(groups)

    existing = {n.path.resolve(): n for n in notes if n.is_hub}
    written_paths, hub_links = set(), defaultdict(list)
    for key in sorted(groups, key=lambda k: (-len(groups[k]), k)):
        sections = sorted(groups[key], key=lambda e: -e["pair"].score)
        members_idx, kept = [], []
        for e in sections:
            new = [x for x in (e["pair"].a, e["pair"].b) if x not in members_idx]
            if len(members_idx) + len(new) > args.max_hub_size:
                continue
            members_idx.extend(new)
            kept.append(e)
        if not kept:
            continue
        if key.startswith("~"):
            display = key[1:]
        else:
            raw = [notes[corpus[m]].prose for m in members_idx]
            display = display_case(key, raw)
        base = safe_filename(f"{args.hub_prefix}{display}")
        path = hub_dir / f"{base}{FILE_EXTENSION}"
        n_try = 2
        while True:
            rp = path.resolve()
            if rp in written_paths:
                pass
            elif not path.exists():
                break
            elif rp in existing:
                hub = existing[rp]
                status = str(hub.fm.get("status", "suggested")).lower()
                edited = hub.fm.get("mdtagger_hash") != body_hash(hub.body)
                if status == "suggested" and not edited:
                    break
            path = hub_dir / f"{base} ({n_try}){FILE_EXTENSION}"
            n_try += 1
        written_paths.add(path.resolve())

        members = [resolver.link_name(corpus[m]) for m in members_idx]
        body = hub_body(display, members, kept, resolver, notes, corpus)
        fm = [f"{HUB_FLAG}: true", "status: suggested",
              f"concept: {yaml_quote(display)}", "members:"]
        fm += [f"  - {yaml_link(m)}" for m in members]
        fm.append("pairs:")
        for e in kept:
            a = resolver.link_name(corpus[e["pair"].a])
            b = resolver.link_name(corpus[e["pair"].b])
            fm.append(f"  - {yaml_quote(f'[[{a}]] ↔ [[{b}]]')}")
        fm.append(f"mdtagger_hash: {body_hash(body)}")
        text = "---\n" + "\n".join(fm) + "\n---\n" + body
        if write_atomic(path, text, dry_run=args.dry_run):
            stats["hubs_written"] += 1
        stats["hubs"] += 1
        hub_name = path.relative_to(args.vault).with_suffix("").as_posix()
        for m in members_idx:
            hub_links[corpus[m]].append(hub_name)

    # Old suggested hubs that are no longer produced
    for rp, hub in existing.items():
        if rp in written_paths:
            continue
        status = str(hub.fm.get("status", "suggested")).lower()
        if status != "suggested":
            continue
        if hub.fm.get("mdtagger_hash") == body_hash(hub.body) and not args.keep_stale:
            if not args.dry_run:
                os.remove(rp)
            stats["hubs_removed"] += 1
        else:
            stats["hubs_stale_kept"].append(hub.rel)

    if args.link_back:
        for g in corpus:
            names = sorted(set(hub_links.get(g, [])))
            update_properties(notes[g], {KEY_HUBS: names}, args, stats)
    return hub_links


# Fingerprint of a hub's body, to tell whether you've edited it
def body_hash(body: str) -> str:
    return hashlib.sha256(body.replace("\r\n", "\n").encode("utf-8")).hexdigest()[:16]


# Quote a string for YAML
def yaml_quote(s: str) -> str:
    return '"' + s.replace("\\", "\\\\").replace('"', '\\"') + '"'


# Write property changes to a note, only if something changed
def update_properties(note: Note, updates: dict, args, stats) -> None:
    current = {k: links_in_value(note.fm.get(k)) for k in updates}
    if all(current[k] == v for k, v in updates.items()) and all(
            (k in note.fm) == bool(v) for k, v in updates.items()):
        return
    new_text = set_managed_keys(note, updates)
    if new_text is None:
        stats["skipped_frontmatter"].append(note.rel)
        return
    if write_atomic(note.path, new_text, note.newline, note.bom, dry_run=args.dry_run):
        stats["notes_written"] += 1


# Direct mode: write related_suggested / related_stretch into each note
def write_direct(notes, resolver, data, pairs, args, stats):
    corpus = data["corpus"]
    sug, stretch = defaultdict(list), defaultdict(list)
    for p in pairs:
        target = stretch if p.stretch else sug
        target[p.a].append((p.score, p.b))
        target[p.b].append((p.score, p.a))
    for k, g in enumerate(corpus):
        s = [resolver.link_name(corpus[j]) for _, j in sorted(sug[k], key=lambda x: -x[0])]
        t = [resolver.link_name(corpus[j]) for _, j in sorted(stretch[k], key=lambda x: -x[0])]
        update_properties(notes[g], {KEY_SUGGESTED: s, KEY_STRETCH: t}, args, stats)


# Create a core Bases view for reviewing results (first run only)
def write_base_file(args, hub_mode: bool, stats) -> None:
    if hub_mode:
        path = args.vault / args.hub_folder / "MDTagger Hubs.base"
        text = (
            "filters:\n"
            "  and:\n"
            f'    - file.hasProperty("{HUB_FLAG}")\n'
            "views:\n"
            "  - type: table\n"
            "    name: Hubs to review\n"
            "    filters:\n"
            "      and:\n"
            "        - 'status == \"suggested\"'\n"
            "    order:\n"
            "      - file.name\n      - concept\n      - members\n      - status\n"
            "  - type: table\n"
            "    name: All hubs\n"
            "    order:\n"
            "      - file.name\n      - concept\n      - members\n      - status\n")
    else:
        path = args.vault / "MDTagger Review.base"
        text = (
            "filters:\n"
            "  and:\n"
            f'    - file.hasProperty("{KEY_SUGGESTED}")\n'
            "views:\n"
            "  - type: table\n"
            "    name: Suggested links\n"
            "    order:\n"
            f"      - file.name\n      - {KEY_SUGGESTED}\n      - {KEY_STRETCH}\n"
            f"      - {KEY_ACCEPTED}\n      - {KEY_REJECTED}\n")
    if not path.exists() and not args.dry_run:
        write_atomic(path, text)
        stats["created"].append(path.relative_to(args.vault).as_posix())


# Write the 'MDTagger Report' note summarising every connection
def write_report(notes, resolver, data, explained, args, info, stats) -> None:
    if args.no_report:
        return
    path = args.vault / args.report_name
    if path.exists():
        existing = read_note(path, args.vault)
        if existing is None or not existing.is_report:
            warn(f"{args.report_name} exists and wasn't written by this script; not replacing it.")
            return
    corpus = data["corpus"]
    lines = ["---", f"{REPORT_FLAG}: true", "---",
             "# MDTagger report", "",
             f"- **Mode:** {info['mode']}",
             f"- **Model:** {info['model']}",
             f"- **Notes analysed:** {len(corpus)}",
             f"- **Similarity threshold:** {info['threshold']:.3f} ({info['why']})",
             f"- **Connections found:** {len(explained)}", "",
             "| Note | Connected to | Similarity | Shared idea |",
             "|---|---|---|---|"]
    for e in explained:
        p = e["pair"]
        a = resolver.link_name(corpus[p.a])
        b = resolver.link_name(corpus[p.b])
        idea = escape_md(e["concept"]) if e["concept"] else "different words, similar meaning"
        tag = " (stretch)" if p.stretch else ""
        lines.append(f"| [[{a}]] | [[{b}]]{tag} | {p.cosine:.2f} | {idea} |")
    if stats["skipped_frontmatter"]:
        lines += ["", "## Notes skipped because their properties could not be edited safely", ""]
        lines += [f"- [[{r}]]" for r in stats["skipped_frontmatter"]]
    if write_atomic(path, "\n".join(lines) + "\n", dry_run=args.dry_run):
        stats["created"].append(args.report_name)


# --------------------------------------------------------------------------
# Actions
# --------------------------------------------------------------------------

# Counters for the end-of-run summary
def new_stats():
    return dict(notes_written=0, hubs=0, hubs_written=0, hubs_removed=0,
                hubs_stale_kept=[], skipped_frontmatter=[], created=[])


# Main run: find connections, then write hubs (default) or direct links
def run_link(args) -> None:
    started = time.time()
    hub_mode = not args.direct
    notes, resolver, corpus = load_vault(args.vault, args)
    log(f"Vault: {args.vault}  ({len(notes)} Markdown files, {len(corpus)} notes to analyse)")
    if len(corpus) < 2:
        sys.exit("Need at least two notes with text to compare.")
    data = compute(notes, resolver, corpus, args, started)
    if len(data["corpus"]) < 2:
        sys.exit("Fewer than two notes could be embedded. Run again to continue.")
    pairs, threshold, why = select_pairs(notes, resolver, data, args)
    log(f"Similarity threshold {threshold:.3f} ({why}); {len(pairs)} connections")
    explained = explain_pairs(notes, data, pairs)

    stats = new_stats()
    if hub_mode:
        write_hubs(notes, resolver, data, explained, args, stats)
    else:
        write_direct(notes, resolver, data, pairs, args, stats)
    write_base_file(args, hub_mode, stats)
    info = dict(mode="hub" if hub_mode else "direct",
                model=getattr(data["embedder"], "signature", args.model),
                threshold=threshold, why=why)
    write_report(notes, resolver, data, explained, args, info, stats)

    verb = "Would write" if args.dry_run else "Wrote"
    log("")
    if hub_mode:
        log(f"{verb} {stats['hubs_written']} hub notes ({stats['hubs']} hubs in total) "
            f"in '{args.hub_folder}/'.")
        if stats["hubs_removed"]:
            log(f"Removed {stats['hubs_removed']} unedited hubs that no longer apply.")
        if stats["hubs_stale_kept"]:
            log(f"Kept {len(stats['hubs_stale_kept'])} hubs that no longer apply because "
                "you edited them.")
    if stats["notes_written"] or not hub_mode or args.link_back:
        log(f"{verb} properties in {stats['notes_written']} notes.")
    if stats["skipped_frontmatter"]:
        log(f"Skipped {len(stats['skipped_frontmatter'])} notes whose properties couldn't "
            "be edited safely (listed in the report).")
    for c in stats["created"]:
        log(f"{verb} {c}")
    log(f"Done in {time.time() - started:.0f}s.")


# --evaluate: hide existing links and score how well each method finds them
def run_evaluate(args) -> None:
    started = time.time()
    args._strip_links = True          # links must not leak into the text
    notes, resolver, corpus = load_vault(args.vault, args)
    data = compute(notes, resolver, corpus, args, started)
    corpus, pos, E = data["corpus"], data["pos"], data["E"]
    n = len(corpus)
    gold = gold_pairs_local(notes, resolver, corpus, pos)
    nbrs = defaultdict(set)
    for a, b in gold:
        nbrs[a].add(b)
        nbrs[b].add(a)
    queries = [i for i in range(n) if len(nbrs[i]) >= 2]
    log(f"Notes analysed: {n}; existing links between them: {len(gold)}; "
        f"notes used as tests (2+ links): {len(queries)}")
    if not queries:
        sys.exit("Not enough linked notes to evaluate. Add some [[links]] first.")

    G = build_graph(notes, resolver, set(corpus))
    k = args.top_k
    methods = {"keywords (BM25)": [], "meaning (embeddings)": [],
               "hybrid": [], "hybrid + link graph": []}
    for i in queries:
        g = corpus[i]
        removed = list(G.edges(g))
        G.remove_edges_from(removed)
        cand_global = [corpus[j] for j in set(data["emb"][i]) | set(data["bm"][i])]
        aa = {pos[x]: v for x, v in adamic_adar(G, g, cand_global).items()}
        G.add_edges_from(removed)
        rankings = {
            "keywords (BM25)": data["bm"][i],
            "meaning (embeddings)": data["emb"][i],
            "hybrid": [j for j, _ in sorted(fuse(i, data["emb"][i], data["bm"][i], {}, 0).items(),
                                            key=lambda kv: (-kv[1], kv[0]))],
            "hybrid + link graph": [j for j, _ in sorted(
                fuse(i, data["emb"][i], data["bm"][i], aa, args.graph_weight).items(),
                key=lambda kv: (-kv[1], kv[0]))],
        }
        truth = nbrs[i]
        for name, ranked in rankings.items():
            top = ranked[:k]
            hits = sum(1 for j in top if j in truth)
            rr = next((1.0 / (r + 1) for r, j in enumerate(ranked) if j in truth), 0.0)
            methods[name].append((hits / k, hits / len(truth), rr))

    log("")
    log(f"{'method':<24}{'precision@' + str(k):>14}{'recall@' + str(k):>12}{'MRR':>8}")
    for name, rows in methods.items():
        arr = np.array(rows)
        log(f"{name:<24}{arr[:, 0].mean():>14.3f}{arr[:, 1].mean():>12.3f}{arr[:, 2].mean():>8.3f}")
    rand = np.mean([min(k, len(nbrs[i])) / max(n - 1, 1) for i in queries]) * 1.0
    log(f"{'random guessing':<24}{rand:>14.3f}")
    sims = [float(E[a] @ E[b]) for a, b in gold]
    if sims:
        log("")
        log("Similarity of your existing links: "
            f"median {np.median(sims):.3f}, 25th percentile {np.percentile(sims, 25):.3f}. "
            "The 25th percentile is the default threshold for suggestions.")
    log(f"Done in {time.time() - started:.0f}s.")


# --migrate: remove old MDTagger.py tag blocks
def run_migrate(args) -> None:
    changed, orphans, tags = 0, [], Counter()
    notes = [n for n in (read_note(p, args.vault) for p in iter_markdown(args.vault, args.exclude)) if n]
    for n in notes:
        lines = n.text.split("\n")
        starts = [i for i, l in enumerate(lines) if l.strip() == OLD_TAG_START]
        ends = [i for i, l in enumerate(lines) if l.strip() == OLD_TAG_END]
        if not starts and not ends:
            continue
        if len(starts) != 1 or len(ends) != 1 or starts[0] > ends[0]:
            orphans.append(n.rel)
            continue
        s, e = starts[0], ends[0]
        for l in lines[s + 1: e]:
            for m in WIKILINK_RE.finditer(l):
                tags[m.group(2).strip().lower()] += 1
        del lines[s: e + 1]
        while s > 0 and s <= len(lines) and lines[s - 1].strip() == "" and (
                s == len(lines) or lines[s].strip() == ""):
            del lines[s - 1]
            s -= 1
        text = "\n".join(lines)
        if not text.endswith("\n"):
            text += "\n"
        if write_atomic(n.path, text, n.newline, n.bom, dry_run=args.dry_run):
            changed += 1
    verb = "Would remove" if args.dry_run else "Removed"
    log(f"{verb} old MDTagger tag blocks from {changed} notes.")
    if orphans:
        log("Left alone (marker lines don't pair up; check by hand):")
        for r in orphans:
            log(f"  {r}")
    ghosts = [n.rel for n in notes if n.title.lower() in tags and not n.text.strip()]
    if ghosts:
        log("Empty notes that look like they were created by clicking old tags "
            "(not deleted; remove them yourself if you don't want them):")
        for r in ghosts:
            log(f"  {r}")


# --download: one-time model download (needs internet)
def run_download(args) -> None:
    need("sentence_transformers", "sentence-transformers")
    from sentence_transformers import SentenceTransformer
    model_id = args.download
    dest = Path(args.download_to) if args.download_to else SCRIPT_DIR / "models" / model_id.split("/")[-1]
    log(f"Downloading {model_id} to {dest} ...")
    try:
        model = SentenceTransformer(model_id)
    except Exception as exc:
        sys.exit(f"Download failed: {exc}\n"
                 "For EmbeddingGemma: sign in at huggingface.co, accept Google's Gemma "
                 "licence on the model page, then run 'hf auth login' and try again.")
    model.save(str(dest))
    log(f"Saved. From now on run offline with:  --model \"{dest}\"")


# --------------------------------------------------------------------------
# Command line
# --------------------------------------------------------------------------

# Read --timebudget: minutes, or 'none' for no limit
def parse_budget(value: str):
    if value.strip().lower() in ("none", "off", "unlimited"):
        return None
    try:
        minutes = float(value)
    except ValueError:
        raise argparse.ArgumentTypeError("use a number of minutes or 'none'")
    if minutes <= 0:
        raise argparse.ArgumentTypeError("must be more than 0 (or 'none')")
    return minutes


# Command-line options
def parse_args(argv=None):
    ap = argparse.ArgumentParser(
        description="Find related notes in an Obsidian vault and explain why they connect.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("vault", nargs="?", help="Path to the Obsidian vault folder")

    mode = ap.add_argument_group("what to do")
    mode.add_argument("--direct", action="store_true",
                      help="Write suggested links into each note's properties instead of "
                           "creating hub notes")
    mode.add_argument("--evaluate", action="store_true",
                      help="Measure how well the methods rediscover your existing links; "
                           "writes nothing")
    mode.add_argument("--migrate", action="store_true",
                      help="Remove the tag blocks written by the old MDTagger.py")
    mode.add_argument("--download", metavar="MODEL_ID",
                      help="One-time download of a model (needs internet), e.g. "
                           "google/embeddinggemma-300m")
    mode.add_argument("--download-to", metavar="DIR", help="Folder to save the downloaded model in")
    mode.add_argument("--dry-run", action="store_true", help="Show what would change; write nothing")

    model = ap.add_argument_group("model")
    model.add_argument("--model", default=None,
                       help="Local model folder (default: models/embeddinggemma-300m next to "
                            "this script), or 'lsa' for a no-model fallback")
    model.add_argument("--prompt-style", choices=["auto", "gemma", "plain"], default="auto",
                       help="Prompt format; 'auto' uses EmbeddingGemma's document prompt "
                            "when the model folder name contains 'embeddinggemma'")
    model.add_argument("--max-seq", type=int, default=512,
                       help="Max tokens per passage (EmbeddingGemma supports up to 2048)")
    model.add_argument("--dims", type=int, default=None,
                       help="Truncate vectors (EmbeddingGemma: 768, 512, 256 or 128)")
    model.add_argument("--bf16", action="store_true",
                       help="Use bfloat16 (only faster on CPUs with bf16 support)")
    model.add_argument("--device", default=None, help="cpu or cuda; picked automatically if not set")
    model.add_argument("--batch-size", type=int, default=16)
    model.add_argument("--time-budget", "--timebudget", dest="time_budget",
                       type=parse_budget, default=30.0,
                       help="Minutes to spend embedding before stopping (progress is saved; "
                            "the next run continues). 'none' = no limit")

    tune = ap.add_argument_group("tuning")
    tune.add_argument("--top-k", type=int, default=5, help="Connections per note")
    tune.add_argument("--stretch", type=int, default=1,
                      help="Extra 'stretch' connections per note from a different folder")
    tune.add_argument("--min-similarity", type=float, default=None,
                      help="Similarity threshold (default: calibrated from your existing links)")
    tune.add_argument("--graph-weight", type=float, default=0.5,
                      help="Weight of the existing-link boost")
    tune.add_argument("--candidates", type=int, default=30,
                      help="Candidates per note taken from each method before merging")
    tune.add_argument("--passage-words", type=int, default=180, help="Target words per passage")
    tune.add_argument("--min-words", type=int, default=5, help="Ignore notes shorter than this")
    tune.add_argument("--exclude", action="append", default=[], metavar="FOLDER",
                      help="Vault folder to ignore (repeatable), e.g. --exclude Templates")

    out = ap.add_argument_group("output")
    out.add_argument("--hub-folder", default="Hubs", help="Folder for hub notes")
    out.add_argument("--hub-prefix", default="Hub - ", help="Start of every hub note's name")
    out.add_argument("--max-hub-size", type=int, default=15, help="Most notes in one hub")
    out.add_argument("--link-back", action="store_true",
                     help="Hub mode: also list each note's hubs in a 'hubs' property")
    out.add_argument("--keep-stale", action="store_true",
                     help="Hub mode: keep unedited hubs that no longer apply")
    out.add_argument("--report-name", default="MDTagger Report.md")
    out.add_argument("--no-report", action="store_true")

    args = ap.parse_args(argv)
    if args.download:
        return args
    if not args.vault:
        ap.error("the vault path is required")
    args.model = args.model or str(DEFAULT_MODEL_DIR)
    args.vault = Path(args.vault).expanduser().resolve()
    if not args.vault.is_dir():
        ap.error(f"not a folder: {args.vault}")
    if sum([args.evaluate, args.migrate]) > 1:
        ap.error("choose one of --evaluate or --migrate")
    return args


# Entry point: pick the action; keep everything offline
def main(argv=None) -> None:
    args = parse_args(argv)
    if args.download:
        run_download(args)
        return
    # Never touch the network during normal runs.
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    if args.migrate:
        run_migrate(args)
    elif args.evaluate:
        run_evaluate(args)
    else:
        run_link(args)


if __name__ == "__main__":
    main()
