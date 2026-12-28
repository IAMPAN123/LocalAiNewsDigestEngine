import os
import sys
import re
import json
import sqlite3
import hashlib
import textwrap
import shutil
from datetime import datetime
from difflib import SequenceMatcher
from urllib.parse import urljoin, urlparse, urlunparse
import numpy as np
from sklearn.cluster import AgglomerativeClustering
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import normalize
from langdetect import detect, LangDetectException
from bs4 import BeautifulSoup
import trafilatura
from openai import OpenAI
from playwright.sync_api import sync_playwright, TimeoutError as PlaywrightTimeout
import requests
import time
import getpass
import argparse
import logging
import math
import subprocess
import sys
import tempfile
from dotenv import load_dotenv

# Load Firebase credentials from local .env file
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
load_dotenv(os.path.join(BASE_DIR, ".env"))

# Ensure UTF-8 printing works on Windows terminals (for Chinese/Malay)
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

# =====================================================================
# CONFIGURATION
# =====================================================================
LOCAL_MODEL = "llama3.2"            # Or "qwen2.5:1.5b" for stronger Malay/Chinese
EMBEDDING_MODEL = "bge-m3"          # Multilingual embedding model in Ollama
AUTH_STATE_FILE = "auth_state.json"
DB_FILE = "seen_articles.db"
SOURCES_FILE = "sources.json"
CONFIG_FILE = "user_config.json"
JS_DELAY_MS = 3000
MIN_ARTICLE_LENGTH = 300
HOMEPAGE_SCROLL_COUNT = 3
MAX_CHUNK_CHARS = 3500              # Safe chunk size for small local LLM context windows
EMBED_CLUSTER_THRESHOLD = 0.28      # Cosine distance threshold (lower = stricter clusters)
TFIDF_CLUSTER_THRESHOLD = 0.75

VALID_TREATMENTS = ("summarize", "clean_only", "keep_separate")

FIREBASE_PROJECT_ID = os.getenv("FIREBASE_PROJECT_ID", "").strip()
FIREBASE_WEB_API_KEY = os.getenv("FIREBASE_WEB_API_KEY", "").strip()

FIREBASE_SESSION_FILE = "firebase_session.json"
LOCAL_SYNC_STAGING_DIR = "sync_staging"
READABLE_SUBFOLDER = "Readable"
SCHEMA_VERSION = "1.0"

RELAY_WEBHOOK_URL = "https://script.google.com/macros/s/AKfycby-Q4SxIQj2jq67B4Qdh8h0tRg12NsBYMvxQ7U4zH7tj_j3VBTWvWvoR-sI3o61IHWDJQ/exec"
RELAY_APP_SECRET = "change-this-to-a-random-secret-key"

LOCK_FILE = "pipeline.lock"
SCHEDULER_LOG_FILE = "scheduler.log"
TASK_COLLECT_NAME = "LocalAINews_AutoCollect"
TASK_DIGEST_NAME = "LocalAINews_AutoDigest"
EMBED_MODEL = "bge-m3"
OLLAMA_BASE_URL = "http://localhost:11434"
INCREMENTAL_MERGE_MAX_DIST = 0.38  # Cosine distance cutoff before LLM verification gate

WINDOWS_RESERVED_NAMES = {
    "CON", "PRN", "AUX", "NUL",
    *(f"COM{i}" for i in range(1, 10)),
    *(f"LPT{i}" for i in range(1, 10)),
}

TARGET_LANG_CODES = {
    "English": {"en"},
    "Malay (Bahasa Melayu)": {"ms", "id"},
    "Simplified Chinese": {"zh-cn", "zh-tw"},
}

client = OpenAI(
    base_url="http://localhost:11434/v1",
    api_key="ollama"
)

BAD_CONTENT_INDICATORS = [
    "subscribe to continue reading",
    "already a subscriber? log in",
    "sign in to read the full article",
    "please enable javascript",
    "access denied",
    "403 forbidden",
    "you have reached your limit of free articles",
    "verify you are human",
    "datadome",
]

SKIP_URL_PATTERNS = (
    "/login", "/signin", "/signup", "/register", "/subscribe", "/subscription",
    "/membership", "/plans", "/pricing", "/account", "/profile", "/about",
    "/contact", "/privacy", "/terms", "/advertise", "/careers", "/faq",
    "/help", "/tag/", "/tags/", "/category/", "/author/", "/video/", "/videos/",
    "/podcast", "/newsletter", "/games", "/cooking", "/wirecutter", "/athletic",
    "/search", "/archive", "/epaper", "mailto:", "javascript:", "#"
)

ARTICLE_URL_REGEX = re.compile(
    r"(/202\d/\d{2}/|"
    r"/(news|columns|letters|story|article|world|nation|business|sport|tech)/\d+|"
    r"-\d{5,}|"
    r"/[a-z0-9]+-[a-z0-9]+-[a-z0-9]+-[a-z0-9]+)",
    re.IGNORECASE
)

# =====================================================================
# PER-SOURCE CONFIGURATION MANAGEMENT (sources.json)
# =====================================================================
def load_sources() -> list[dict]:
    if not os.path.exists(SOURCES_FILE):
        return []
    with open(SOURCES_FILE, "r", encoding="utf-8") as f:
        return json.load(f)

def save_sources(sources: list[dict]):
    with open(SOURCES_FILE, "w", encoding="utf-8") as f:
        json.dump(sources, f, indent=2, ensure_ascii=False)

def choose_treatment() -> str:
    print("  Select treatment for this source:")
    print("    1. summarize     (Summarize; participates in topic clustering in digest mode)")
    print("    2. clean_only    (Extract & clean text only; no summary, no clustering)")
    print("    3. keep_separate (Exclude from summary & clustering; keep full text separate)")
    t_choice = input("  Choice (1-3, default 1): ").strip()
    return {"1": "summarize", "2": "clean_only", "3": "keep_separate"}.get(t_choice, "summarize")

def manage_sources_menu():
    while True:
        sources = load_sources()
        print("\n" + "=" * 65)
        print(" CONFIGURED NEWS SOURCES")
        print("=" * 65)
        if not sources:
            print("  (No sources configured yet.)")
        else:
            for idx, s in enumerate(sources, start=1):
                print(f"  [{idx}] {s['name']} | {s['treatment'].upper()} | {s['url']}")

        print("\nOptions: (a) Add source | (e) Edit treatment | (d) Delete source | (b) Back")
        cmd = input("Select: ").strip().lower()

        if cmd == "a":
            name = input("  Source name (e.g., MalaysiaKini EN): ").strip()
            url = input("  Source URL (e.g., https://www.malaysiakini.com/en): ").strip()
            if name and url:
                treatment = choose_treatment()
                sources.append({"name": name, "url": url, "treatment": treatment})
                save_sources(sources)
                print(f"  Added '{name}' with treatment '{treatment}'.")
        elif cmd == "e" and sources:
            try:
                idx = int(input("  Enter source number to edit: ").strip()) - 1
                if 0 <= idx < len(sources):
                    print(f"  Editing '{sources[idx]['name']}' (current: {sources[idx]['treatment']})")
                    sources[idx]["treatment"] = choose_treatment()
                    save_sources(sources)
                    print("  Updated.")
            except ValueError:
                print("  Invalid number.")
        elif cmd == "d" and sources:
            try:
                idx = int(input("  Enter source number to delete: ").strip()) - 1
                if 0 <= idx < len(sources):
                    removed = sources.pop(idx)
                    save_sources(sources)
                    print(f"  Deleted '{removed['name']}'.")
            except ValueError:
                print("  Invalid number.")
        elif cmd == "b":
            break

# =====================================================================
# DEDUPLICATION (SQLite + Title Similarity)
# =====================================================================
def init_db():
    conn = sqlite3.connect(DB_FILE)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS articles (
            url_hash TEXT PRIMARY KEY,
            content_hash TEXT,
            title TEXT
        )
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS daily_articles (
            date TEXT NOT NULL,
            article_id TEXT NOT NULL,
            url TEXT NOT NULL,
            title TEXT,
            source_name TEXT,
            pub_date TEXT,
            treatment TEXT,
            content TEXT,
            status TEXT NOT NULL DEFAULT 'scraped',
            detail_level TEXT DEFAULT 'normal',
            filter_reason TEXT DEFAULT '',
            summary TEXT DEFAULT '',
            created_at TEXT,
            updated_at TEXT,
            PRIMARY KEY (date, article_id)
        )
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS daily_digests (
            date TEXT PRIMARY KEY,
            language TEXT,
            digest_json TEXT NOT NULL,
            updated_at TEXT NOT NULL
        )
    """)
    conn.commit()
    return conn

def normalize_url(url: str) -> str:
    parsed = urlparse(url)
    return urlunparse((parsed.scheme, parsed.netloc.lower(), parsed.path.rstrip("/"), "", "", ""))

def is_duplicate(conn, url: str, title: str = "", content: str = "") -> bool:
    cur = conn.cursor()
    url_hash = hashlib.sha256(normalize_url(url).encode()).hexdigest()

    if cur.execute("SELECT 1 FROM articles WHERE url_hash = ?", (url_hash,)).fetchone():
        return True

    if content:
        snippet = re.sub(r"\s+", " ", content[:500].lower()).strip()
        content_hash = hashlib.sha256(snippet.encode()).hexdigest()
        if cur.execute("SELECT 1 FROM articles WHERE content_hash = ?", (content_hash,)).fetchone():
            return True

    if title:
        clean_title = title.lower().strip()
        for (existing_title,) in cur.execute("SELECT title FROM articles"):
            if existing_title and SequenceMatcher(None, clean_title, existing_title.lower()).ratio() > 0.85:
                return True

    return False

def save_article_record(conn, url: str, title: str, content: str):
    url_hash = hashlib.sha256(normalize_url(url).encode()).hexdigest()
    snippet = re.sub(r"\s+", " ", content[:500].lower()).strip()
    content_hash = hashlib.sha256(snippet.encode()).hexdigest()
    conn.execute(
        "INSERT OR IGNORE INTO articles (url_hash, content_hash, title) VALUES (?, ?, ?)",
        (url_hash, content_hash, title)
    )
    conn.commit()

# =====================================================================
# BROWSER CONTEXT WITH STEALTH SETTINGS
# =====================================================================
def create_browser_context(playwright, headless: bool = True):
    browser = playwright.chromium.launch(
        headless=headless,
        args=["--disable-blink-features=AutomationControlled"]
    )
    context_args = {
        "user_agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
        "viewport": {"width": 1366, "height": 768},
        "locale": "en-US",
    }
    if os.path.exists(AUTH_STATE_FILE):
        context_args["storage_state"] = AUTH_STATE_FILE
        print(f"Loaded saved session cookies from {AUTH_STATE_FILE}.")

    context = browser.new_context(**context_args)
    context.add_init_script("Object.defineProperty(navigator, 'webdriver', {get: () => undefined});")
    return browser, context

def login_and_save_cookies(login_url: str):
    print(f"\nOpening browser to {login_url}...")
    print("Log in to your account. Once finished, press ENTER in this terminal to save cookies.")
    with sync_playwright() as p:
        browser, context = create_browser_context(p, headless=False)
        page = context.new_page()
        page.goto(login_url)
        input("\n>>> Press ENTER here AFTER you have logged in... ")
        context.storage_state(path=AUTH_STATE_FILE)
        browser.close()
    print(f"Session cookies saved to {AUTH_STATE_FILE}.\n")

# =====================================================================
# ARTICLE LINK DISCOVERY & EXTRACTION
# =====================================================================
URL_DATE_REGEX = re.compile(r"/(202\d)[/-](\d{2})[/-](\d{2})(?:/|$|-)")

def url_has_older_date(url: str, today_str: str) -> bool:
    #Returns True if the URL explicitly contains a date that is not today.
    match = URL_DATE_REGEX.search(url)
    if not match:
        return False
    url_date = f"{match.group(1)}-{match.group(2)}-{match.group(3)}"
    return url_date != today_str

def discover_article_links(page, base_url: str) -> list:
    print(f"Loading homepage: {base_url}...")
    try:
        page.goto(base_url, wait_until="domcontentloaded", timeout=30000)
        page.wait_for_timeout(JS_DELAY_MS)
        for _ in range(HOMEPAGE_SCROLL_COUNT):
            page.evaluate("window.scrollTo(0, document.body.scrollHeight)")
            page.wait_for_timeout(1200)
    except PlaywrightTimeout:
        print("Warning: Homepage load timed out, attempting to parse loaded HTML anyway...")

    html = page.content()
    lower_html = html.lower()
    if any(w in lower_html for w in ("verify you are human", "enable js and disable any ad blocker", "captcha-delivery")):
        print("ERROR: Homepage blocked by anti-bot/CAPTCHA. Try visible browser mode.")
        return []

    soup = BeautifulSoup(html, "html.parser")
    for tag in soup.find_all(["header", "nav", "footer", "aside"]):
        tag.decompose()

    base_domain = urlparse(base_url).netloc.lower().replace("www.", "")
    seen = set()
    scored_links = []

    for a in soup.find_all("a", href=True):
        href = urljoin(base_url, a["href"])
        parsed = urlparse(href)
        link_domain = parsed.netloc.lower().replace("www.", "")

        if base_domain not in link_domain:
            continue

        path_lower = parsed.path.lower()
        if not path_lower or path_lower == "/":
            continue
        if any(pat in path_lower for pat in SKIP_URL_PATTERNS):
            continue

        norm = normalize_url(href)
        if norm in seen:
            continue

        title_text = a.get_text(" ", strip=True)
        word_count = len(title_text.split())

        score = 0
        if ARTICLE_URL_REGEX.search(parsed.path):
            score += 3
        if a.find_parent(["article", "h1", "h2", "h3", "h4"]) or a.find(["h1", "h2", "h3", "h4"]):
            score += 2
        if word_count >= 5:
            score += 2
        elif word_count < 3 and not ARTICLE_URL_REGEX.search(parsed.path):
            continue

        if score >= 3:
            seen.add(norm)
            scored_links.append((score, norm, title_text))

    scored_links.sort(key=lambda x: x[0], reverse=True)
    return [(url, title) for _, url, title in scored_links]

def clean_extracted_text(text: str) -> str:
    #Removes leftover 'Read more', social prompts, and excessive blank lines.
    lines = []
    junk_patterns = re.compile(
        r"^(read more|also read|related|follow us|share this|advertisement|subscribe)\b",
        re.IGNORECASE
    )
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or junk_patterns.match(stripped):
            continue
        lines.append(stripped)
    return "\n\n".join(lines)

def fetch_and_validate_article(page, url: str) -> tuple[str | None, str | None, str | None]:
    expected_domain = urlparse(url).netloc.lower().replace("www.", "")

    try:
        response = page.goto(url, wait_until="domcontentloaded", timeout=30000)
    except PlaywrightTimeout:
        return None, None, "Page timed out while loading."
    except Exception as e:
        return None, None, f"Navigation failed: {e}"

    if not response or response.status >= 400:
        status = response.status if response else "No response"
        return None, None, f"HTTP Error {status}."

    try:
        page.wait_for_load_state("networkidle", timeout=8000)
    except PlaywrightTimeout:
        pass
    page.wait_for_timeout(JS_DELAY_MS)

    final_domain = urlparse(page.url).netloc.lower().replace("www.", "")
    if expected_domain not in final_domain and final_domain not in expected_domain:
        return None, None, f"Unexpected redirect to different domain ({final_domain})."

    html = page.content()
    extracted = trafilatura.extract(
        html,
        include_comments=False,
        include_tables=False,
        include_links=False,
        no_fallback=False
    )

    if not extracted or len(extracted.strip()) < MIN_ARTICLE_LENGTH:
        return None, None, "Extracted text is empty or too short (likely blocked or failed to render)."

    lower_text = extracted.lower()
    for indicator in BAD_CONTENT_INDICATORS:
        if indicator in lower_text and len(extracted) < 1200:
            return None, None, f"Paywall or block detected ('{indicator}'). Try logging in first."

    # Extract publication date (YYYY-MM-DD) from HTML metadata
    meta = trafilatura.extract_metadata(html, default_url=url)
    pub_date = meta.date if (meta and meta.date) else None

    return clean_extracted_text(extracted), pub_date, None

def collect_articles_from_sources(conn, sources: list[dict], headless: bool) -> list[dict]:
    #Scrapes ALL new articles published today from each configured source.
    today_str = datetime.now().strftime("%Y-%m-%d")
    collected = []

    with sync_playwright() as p:
        browser, context = create_browser_context(p, headless=headless)
        page = context.new_page()

        for src in sources:
            print(f"\n>>> Source: {src['name']} [{src['treatment'].upper()}] (Target Date: {today_str})")
            links = discover_article_links(page, src["url"])
            if not links:
                print("    No article links found.")
                continue

            print(f"    Scanning {len(links)} candidate link(s) for articles published on {today_str}...")
            count = 0

            for url, title_guess in links:
                # Fast pre-filter: skip URLs that clearly belong to an earlier date
                if url_has_older_date(url, today_str):
                    continue

                if is_duplicate(conn, url, title=title_guess):
                    continue

                article_text, pub_date, error = fetch_and_validate_article(page, url)
                if error:
                    continue

                # Keep only articles published on the day of the session
                if pub_date != today_str:
                    continue

                page_title = title_guess or page.title() or "Untitled Article"
                if is_duplicate(conn, url, title=page_title, content=article_text):
                    continue

                save_article_record(conn, url, page_title, article_text)
                collected.append({
                    "source_name": src["name"],
                    "treatment": src["treatment"],
                    "title": page_title,
                    "url": url,
                    "pub_date": pub_date,
                    "content": article_text,
                })
                count += 1
                print(f"    Collected [{count}] ({pub_date}): {page_title[:65]}")

            print(f"    Finished {src['name']}: {count} article(s) collected for {today_str}.")

        browser.close()
    return collected

# =====================================================================
# TOPIC CLUSTERING & BASELINE EVALUATION (Embeddings vs. TF-IDF)
# =====================================================================
def get_multilingual_embeddings(texts: list[str]) -> np.ndarray:
    #Fetches dense multilingual vectors from Ollama (e.g., bge-m3).
    vectors = []
    for t in texts:
        resp = client.embeddings.create(model=EMBEDDING_MODEL, input=t[:2000])
        vectors.append(resp.data[0].embedding)
    return normalize(np.array(vectors, dtype=np.float32))

def verify_same_event(article_a: dict, article_b: dict) -> bool:
    prompt = (
        f"Article 1:\nTitle: {article_a['title']}\nLead: {article_a['content'][:350]}\n\n"
        f"Article 2:\nTitle: {article_b['title']}\nLead: {article_b['content'][:350]}\n\n"
        f"Do these two articles report on the SAME specific news event or story "
        f"(not just the same broad category like general politics or business)? "
        f"Reply with ONLY 'YES' or 'NO'."
    )
    try:
        response = client.chat.completions.create(
            model=LOCAL_MODEL,
            messages=[
                {"role": "system", "content": "You are a strict news editor. Answer only YES or NO."},
                {"role": "user", "content": prompt},
            ],
            temperature=0.0,
            max_tokens=5,
        )
        answer = response.choices[0].message.content.strip().upper()
        return answer.startswith("YES")
    except Exception:
        # If verification fails, default to keeping them separate to avoid bad merges
        return False


def run_clustering_with_evaluation(articles: list[dict]) -> dict[int, list[dict]]:
    n = len(articles)
    if n == 0:
        return {}
    if n == 1:
        return {0: articles}

    # Focus on Title + Lead paragraph (first 450 chars) to avoid broad-topic dilution
    docs = [f"{a['title']}\n{a['content'][:450]}" for a in articles]

    print("\n" + "=" * 65)
    print(" TOPIC CLUSTERING & BASELINE EVALUATION")
    print("=" * 65)

    # --- Method A: Multilingual Embeddings (Ollama bge-m3) ---
    print(f"Generating multilingual embeddings ({EMBEDDING_MODEL}) for {n} articles...")
    embed_matrix = get_multilingual_embeddings(docs)
    embed_model = AgglomerativeClustering(
        n_clusters=None,
        metric="cosine",
        linkage="complete",
        distance_threshold=EMBED_CLUSTER_THRESHOLD,
    )
    embed_labels = embed_model.fit_predict(embed_matrix)
    n_embed_clusters = len(set(embed_labels))

    embed_sil = (
        silhouette_score(embed_matrix, embed_labels, metric="cosine")
        if 1 < n_embed_clusters < n
        else None
    )

    # --- Method B: TF-IDF Baseline ---
    tfidf_vec = TfidfVectorizer(max_features=3000)
    tfidf_matrix = tfidf_vec.fit_transform(docs).toarray()
    tfidf_model = AgglomerativeClustering(
        n_clusters=None,
        metric="cosine",
        linkage="complete",
        distance_threshold=TFIDF_CLUSTER_THRESHOLD,
    )
    tfidf_labels = tfidf_model.fit_predict(tfidf_matrix)
    n_tfidf_clusters = len(set(tfidf_labels))

    tfidf_sil = (
        silhouette_score(tfidf_matrix, tfidf_labels, metric="cosine")
        if 1 < n_tfidf_clusters < n
        else None
    )

    print(f"  [Multilingual Embeddings] Raw Clusters: {n_embed_clusters} | "
          f"Silhouette Score: {f'{embed_sil:.4f}' if embed_sil is not None else 'N/A'}")
    print(f"  [TF-IDF Baseline]         Raw Clusters: {n_tfidf_clusters} | "
          f"Silhouette Score: {f'{tfidf_sil:.4f}' if tfidf_sil is not None else 'N/A'}")

    # Group raw embedding clusters
    raw_clusters: dict[int, list[dict]] = {}
    for label, article in zip(embed_labels, articles):
        raw_clusters.setdefault(int(label), []).append(article)

    # --- Stage 2: LLM Verification Gate ---
    verified_clusters: dict[int, list[dict]] = {}
    next_id = 0
    splits = 0

    for group in raw_clusters.values():
        if len(group) == 1:
            verified_clusters[next_id] = group
            next_id += 1
            continue

        # Verify each article against the anchor; split out any false positives
        anchor = group[0]
        confirmed = [anchor]
        for candidate in group[1:]:
            if verify_same_event(anchor, candidate):
                confirmed.append(candidate)
            else:
                splits += 1
                verified_clusters[next_id] = [candidate]
                next_id += 1

        verified_clusters[next_id] = confirmed
        next_id += 1

    print(f"  [LLM Verification Gate]   Final Clusters: {len(verified_clusters)} "
          f"(split {splits} false-positive merge(s))")
    print("=" * 65 + "\n")

    return verified_clusters

# =====================================================================
# HIERARCHICAL LOCAL AI SUMMARIZATION (NO SILENT TRUNCATION)
# =====================================================================
def is_correct_language(text: str, target_language: str) -> bool:
    if not text or len(text.strip()) < 20:
        return True
    if "Chinese" in target_language:
        cjk_chars = sum(1 for c in text if "\u4e00" <= c <= "\u9fff")
        return (cjk_chars / max(len(text), 1)) > 0.3
    try:
        return detect(text) in TARGET_LANG_CODES.get(target_language, {"en"})
    except LangDetectException:
        return True

def split_into_chunks(text: str, max_chars: int = MAX_CHUNK_CHARS) -> list[str]:
    #Splits long text along paragraph boundaries so no content is dropped.
    paragraphs = text.split("\n\n")
    chunks, current = [], ""
    for para in paragraphs:
        if len(current) + len(para) + 2 <= max_chars:
            current = f"{current}\n\n{para}".strip()
        else:
            if current:
                chunks.append(current)
            # Handle single giant paragraph
            if len(para) > max_chars:
                for i in range(0, len(para), max_chars):
                    chunks.append(para[i:i + max_chars])
                current = ""
            else:
                current = para
    if current:
        chunks.append(current)
    return chunks

def _call_llm_summary(text: str, language: str, max_words: int, is_cluster: bool = False) -> str:
    unit = "characters" if "Chinese" in language else "words"
    extra_rule = (
        "Combine all provided source articles into one consolidated, de-duplicated summary "
        "that retains distinct facts and perspectives from each source. "
        if is_cluster else ""
    )

    system_prompt = (
        f"You are a concise news summarizer. {extra_rule}"
        f"You MUST write your entire response strictly in {language}. "
        f"Use a maximum of {max_words} {unit}. "
        f"Use plain sentences without markdown, bullet points, or asterisks. "
        f"Only include facts present in the provided text."
    )
    user_prompt = (
        f"Content:\n{text}\n\n"
        f"IMPORTANT: Write the summary strictly in {language} (maximum {max_words} {unit})."
    )

    response = client.chat.completions.create(
        model=LOCAL_MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ],
        temperature=0.1
    )
    summary = response.choices[0].message.content.strip()

    if not is_correct_language(summary, language):
        fix_response = client.chat.completions.create(
            model=LOCAL_MODEL,
            messages=[
                {
                    "role": "system",
                    "content": f"Translate the text into {language}. Output ONLY the translated plain text."
                },
                {"role": "user", "content": summary}
            ],
            temperature=0.0
        )
        summary = fix_response.choices[0].message.content.strip()

    return summary

def summarize_hierarchical(text: str, language: str = "English", max_words: int = 100, is_cluster: bool = False) -> str:
    """
    Map-reduce summarization: if text exceeds MAX_CHUNK_CHARS, summarizes each chunk
    first, then summarizes the combined summaries so no article is silently dropped.
    """
    try:
        if len(text) <= MAX_CHUNK_CHARS:
            return _call_llm_summary(text, language, max_words, is_cluster=is_cluster)

        chunks = split_into_chunks(text, MAX_CHUNK_CHARS)
        print(f"      [Hierarchical] Input ({len(text)} chars) split into {len(chunks)} chunks...")
        intermediate_summaries = []
        for idx, chunk in enumerate(chunks, start=1):
            part = _call_llm_summary(chunk, language, max_words=max(120, max_words), is_cluster=False)
            intermediate_summaries.append(f"[Part {idx}] {part}")

        combined = "\n\n".join(intermediate_summaries)
        # Recurse if combined summaries are still larger than context window
        if len(combined) > MAX_CHUNK_CHARS:
            return summarize_hierarchical(combined, language, max_words, is_cluster=is_cluster)

        return _call_llm_summary(combined, language, max_words, is_cluster=is_cluster)
    except Exception as e:
        return f"Summarization failed: {e}"

def get_summary_preferences() -> tuple[str, int]:
    print("\nSelect summarization language:")
    print("1. English (default)")
    print("2. Malay (Bahasa Melayu)")
    print("3. Chinese (Simplified)")
    lang_choice = input("Choice (1-3): ").strip()

    language_map = {
        "1": "English",
        "2": "Malay (Bahasa Melayu)",
        "3": "Simplified Chinese",
    }
    language = language_map.get(lang_choice, "English")

    max_words_input = input("Enter maximum summary length in words (default 100): ").strip()
    try:
        max_words = int(max_words_input)
        if max_words <= 0:
            max_words = 100
    except ValueError:
        max_words = 100

    return language, max_words

# =====================================================================
# FIREBASE AUTHENTICATION & FIRESTORE DELIVERY (REST API)
# =====================================================================
def load_firebase_session() -> dict | None:
    # Loads saved Firebase auth session (email, uid, id_token, refresh_token, expires_at)
    if not os.path.exists(FIREBASE_SESSION_FILE):
        return None
    try:
        with open(FIREBASE_SESSION_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None

def save_firebase_session(session: dict):
    # Saves Firebase session locally (kept separate from portable user_config.json)
    with open(FIREBASE_SESSION_FILE, "w", encoding="utf-8") as f:
        json.dump(session, f, indent=2)

def refresh_firebase_id_token(session: dict) -> dict | None:
    # Exchanges a long-lived refresh token for a fresh 1-hour Firebase ID token
    refresh_token = session.get("refresh_token")
    if not refresh_token:
        return None

    url = f"https://securetoken.googleapis.com/v1/token?key={FIREBASE_WEB_API_KEY}"
    resp = requests.post(
        url,
        headers={"Content-Type": "application/x-www-form-urlencoded"},
        data={"grant_type": "refresh_token", "refresh_token": refresh_token},
        timeout=30,
    )
    if resp.status_code != 200:
        return None

    data = resp.json()
    session["id_token"] = data["id_token"]
    session["refresh_token"] = data.get("refresh_token", refresh_token)
    session["uid"] = data.get("user_id", session.get("uid"))
    session["expires_at"] = time.time() + int(data.get("expires_in", 3600)) - 120
    save_firebase_session(session)
    return session

def firebase_sign_in_or_register() -> dict:
    # Prompts the user for email and password; signs in or creates a new account
    print("\n" + "=" * 65)
    print(" FIREBASE ACCOUNT SIGN-IN")
    print("=" * 65)
    print("1. Sign in with existing email")
    print("2. Create a new account with email")
    action = input("Select (1 or 2, default 1): ").strip()
    is_signup = (action == "2")

    email = input("Email address: ").strip().lower()
    password = getpass.getpass("Password (min 6 chars): ").strip()

    endpoint = "accounts:signUp" if is_signup else "accounts:signInWithPassword"
    url = f"https://identitytoolkit.googleapis.com/v1/{endpoint}?key={FIREBASE_WEB_API_KEY}"
    resp = requests.post(
        url,
        json={"email": email, "password": password, "returnSecureToken": True},
        timeout=30,
    )
    data = resp.json()
    if resp.status_code != 200:
        err_msg = data.get("error", {}).get("message", resp.text)
        raise RuntimeError(f"Firebase authentication failed: {err_msg}")

    session = {
        "uid": data["localId"],
        "email": data["email"].lower(),
        "id_token": data["idToken"],
        "refresh_token": data["refreshToken"],
        "expires_at": time.time() + int(data.get("expiresIn", 3600)) - 120,
    }
    save_firebase_session(session)
    print(f"  Signed in as {session['email']}")
    return session

def get_valid_firebase_session(interactive: bool = True) -> dict:
    if not FIREBASE_PROJECT_ID or not FIREBASE_WEB_API_KEY:
        raise ValueError("Missing FIREBASE_PROJECT_ID or FIREBASE_WEB_API_KEY in your .env file.")

    session = load_firebase_session()
    if session:
        if time.time() < session.get("expires_at", 0):
            return session
        refreshed = refresh_firebase_id_token(session)
        if refreshed:
            return refreshed
        if not interactive:
            raise RuntimeError("Saved Firebase session expired. Sign in via Option 6.")
        print("  Saved Firebase session expired. Please sign in again.")

    if not interactive:
        raise RuntimeError("Not signed in to Firebase. Sign in via Option 6 for unattended sync.")
    
    return firebase_sign_in_or_register()

def firebase_sign_out():
    # Removes the local Firebase session file to sign the current user out
    if os.path.exists(FIREBASE_SESSION_FILE):
        os.remove(FIREBASE_SESSION_FILE)
        print("  Signed out of Firebase account.")
    else:
        print("  No active Firebase session found.")

def manage_firebase_account_menu():
    # Submenu for signing in, switching accounts, signing out, and editing shared emails
    while True:
        session = load_firebase_session()
        cfg = load_user_config()
        shared = cfg.get("preferences", {}).get("shared_emails", [])

        print("\n" + "=" * 65)
        print(" FIREBASE ACCOUNT & CLOUD SYNC SETTINGS")
        print("=" * 65)
        if session and session.get("email"):
            print(f"  Status        : Signed in as {session['email']}")
        else:
            print("  Status        : Not signed in")
        print(f"  Shared Emails : {', '.join(shared) if shared else 'None'}")
        print("-" * 65)
        print("  1. Sign in / Create account (or Switch account)")
        print("  2. Manage additional shared emails")
        print("  3. Sign out")
        print("  4. Back to Main Menu")

        sub = input("\nSelect an option (1-4): ").strip()

        if sub == "4" or not sub:
            break
        elif sub == "1":
            if not FIREBASE_PROJECT_ID or not FIREBASE_WEB_API_KEY:
                raise ValueError("Missing FIREBASE_PROJECT_ID or FIREBASE_WEB_API_KEY in your .env file.")
            try:
                firebase_sign_in_or_register()
            except Exception as e:
                print(f"\n  {e}")
        elif sub == "2":
            owner_email = session["email"] if (session and session.get("email")) else ""
            if owner_email:
                prompt_shared_emails(cfg, owner_email)
            else:
                raw = input("Enter additional email(s) separated by commas (or 'clear'): ").strip()
                if raw.lower() == "clear":
                    cfg.setdefault("preferences", {})["shared_emails"] = []
                else:
                    emails = [e.strip().lower() for e in raw.split(",") if "@" in e]
                    cfg.setdefault("preferences", {})["shared_emails"] = list(dict.fromkeys(emails))
                save_user_config(cfg)
                print("  Shared emails updated.")
        elif sub == "3":
            firebase_sign_out()

def prompt_shared_emails(cfg: dict, owner_email: str) -> list[str]:
    # Lets the user keep or update additional emails allowed to read this run
    prefs = cfg.setdefault("preferences", {})
    saved = [e.strip().lower() for e in prefs.get("shared_emails", []) if "@" in e]

    print(f"Signed-in account: {owner_email}")
    if saved:
        print(f"Additional shared email(s): {', '.join(saved)}")
        extra = input("Press ENTER to keep, type extra email(s) to add, 'clear' to remove, or 'edit' to replace: ").strip()
    else:
        extra = input("Enter any additional email(s) to share with (comma-separated, or ENTER for none): ").strip()

    if extra.lower() == "clear":
        saved = []
    elif extra.lower() == "edit":
        raw = input("Enter additional email(s) separated by commas: ").strip()
        saved = [e.strip().lower() for e in raw.split(",") if "@" in e]
    elif extra:
        added = [e.strip().lower() for e in extra.split(",") if "@" in e]
        saved = list(dict.fromkeys(saved + added))

    # Remove duplicates and omit owner_email from the extra list (it is always added below)
    saved = [e for e in dict.fromkeys(saved) if e != owner_email.lower()]
    prefs["shared_emails"] = saved
    save_user_config(cfg)
    return list(dict.fromkeys([owner_email.lower()] + saved))

def to_firestore_value(val) -> dict:
    # Recursively converts a Python value into Firestore REST API typed JSON format
    if val is None:
        return {"nullValue": None}
    if isinstance(val, bool):
        return {"booleanValue": val}
    if isinstance(val, int):
        return {"integerValue": str(val)}
    if isinstance(val, float):
        return {"doubleValue": val}
    if isinstance(val, str):
        return {"stringValue": val}
    if isinstance(val, list):
        return {"arrayValue": {"values": [to_firestore_value(v) for v in val]}}
    if isinstance(val, dict):
        return {"mapValue": {"fields": {str(k): to_firestore_value(v) for k, v in val.items()}}}
    return {"stringValue": str(val)}

def firestore_upsert_document(id_token: str, collection: str, doc_id: str, data: dict):
    # Creates or replaces a Firestore document at /collection/doc_id using the user's ID token
    url = (
        f"https://firestore.googleapis.com/v1/projects/{FIREBASE_PROJECT_ID}"
        f"/databases/(default)/documents/{collection}/{doc_id}"
    )
    body = {"fields": {str(k): to_firestore_value(v) for k, v in data.items()}}
    headers = {
        "Authorization": f"Bearer {id_token}",
        "Content-Type": "application/json",
    }
    resp = requests.patch(url, headers=headers, json=body, timeout=30)
    if resp.status_code not in (200, 201):
        raise RuntimeError(f"Firestore write failed ({collection}/{doc_id}): {resp.status_code} {resp.text}")

def deliver_session_to_firebase(
    cfg: dict,
    mode: str,
    language: str,
    processed_articles: list[dict],
    digest_payload: dict | None = None,
    interactive: bool = True,
):
    # Saves local JSON + readable .txt files, then uploads articles first, digest second,
    # and the atomic manifest LAST to Cloud Firestore.
    session = get_valid_firebase_session()
    owner_uid = session["uid"]
    owner_email = session["email"]
    id_token = session["id_token"]
    if interactive:
        allowed_emails = prompt_shared_emails(cfg, owner_email)
    else:
        saved_shared = [
            e.strip().lower()
            for e in cfg.get("preferences", {}).get("shared_emails", [])
            if "@" in e
        ]
        allowed_emails = list(dict.fromkeys([owner_email.lower()] + saved_shared))

    now = datetime.now()
    date_str = now.strftime("%Y-%m-%d")
    run_id = now.strftime("%Y%m%d_%H%M%S")

    local_date_dir = os.path.join(LOCAL_SYNC_STAGING_DIR, date_str)
    local_readable_dir = os.path.join(local_date_dir, READABLE_SUBFOLDER)
    os.makedirs(local_readable_dir, exist_ok=True)

    print("\n" + "=" * 65)
    print(f" FIREBASE CLOUD DELIVERY (Date: {date_str} | Run: {run_id})")
    print("=" * 65)

    manifest_articles = []
    article_by_id: dict[str, dict] = {}
    used_readable_names: set[str] = set()

    # Step 1: Write local copies and upload individual articles to Firestore
    for art in processed_articles:
        art_id = art.get("article_id") or make_article_id(art["url"])
        article_by_id[art_id] = art
        article_doc_id = f"{owner_uid}_{date_str}_{art_id}"

        article_doc = {
            "schema_version": SCHEMA_VERSION,
            "owner_uid": owner_uid,
            "owner_email": owner_email,
            "allowed_emails": allowed_emails,
            "date": date_str,
            "run_id": run_id,
            "article_id": art_id,
            "title": art["title"],
            "source_name": art["source_name"],
            "url": art["url"],
            "pub_date": art.get("pub_date", date_str),
            "treatment": art["treatment"],
            "detail_level": art.get("detail_level", "normal"),
            "language": language,
            "has_summary": bool(art.get("summary")),
            "summary": art.get("summary") or "",
            "full_text": art["content"],
        }

        local_json_path = os.path.join(local_date_dir, f"art_{art_id}.json")
        sha256_hex, size_bytes = write_json_atomic_local(local_json_path, article_doc)

        # Keep human-readable .txt copy locally on PC
        readable_filename = sanitize_filename(art["title"])
        if readable_filename.lower() in used_readable_names:
            readable_filename = f"{readable_filename[:-4]}_{art_id}.txt"
        used_readable_names.add(readable_filename.lower())
        write_text_atomic_local(
            os.path.join(local_readable_dir, readable_filename),
            format_readable_article_txt(art, date_str, language),
        )

        firestore_upsert_document(id_token, "articles", article_doc_id, article_doc)
        manifest_articles.append({
            "article_id": art_id,
            "doc_id": article_doc_id,
            "title": art["title"],
            "source_name": art["source_name"],
            "treatment": art["treatment"],
            "has_summary": bool(art.get("summary")),
            "sha256": sha256_hex,
            "size_bytes": size_bytes,
        })
        print(f"  [Uploaded Article] articles/{article_doc_id}")

    # Step 2: Upload digest document if running in full-day digest mode
    manifest_digest = None
    if digest_payload is not None:
        digest_doc_id = f"{owner_uid}_{run_id}"
        digest_doc = {
            "schema_version": SCHEMA_VERSION,
            "owner_uid": owner_uid,
            "owner_email": owner_email,
            "allowed_emails": allowed_emails,
            "run_id": run_id,
            "date": date_str,
            "language": language,
            "clusters": digest_payload.get("clusters", []),
            "clean_only_ids": digest_payload.get("clean_only_ids", []),
            "keep_separate_ids": digest_payload.get("keep_separate_ids", []),
        }

        d_sha256, d_size = write_json_atomic_local(
            os.path.join(local_date_dir, f"digest_{run_id}.json"),
            digest_doc,
        )
        write_text_atomic_local(
            os.path.join(local_readable_dir, f"Daily_Digest_{run_id}.txt"),
            format_readable_digest_txt(digest_payload, article_by_id, date_str, run_id, language),
        )

        firestore_upsert_document(id_token, "digests", digest_doc_id, digest_doc)
        manifest_digest = {
            "doc_id": digest_doc_id,
            "cluster_count": len(digest_doc["clusters"]),
            "clean_only_count": len(digest_doc["clean_only_ids"]),
            "keep_separate_count": len(digest_doc["keep_separate_ids"]),
            "sha256": d_sha256,
            "size_bytes": d_size,
        }
        print(f"  [Uploaded Digest]  digests/{digest_doc_id}")

    # Step 3: Upload manifest LAST so the Android app never reads an incomplete run
    manifest_doc_id = f"{owner_uid}_{run_id}"
    manifest_doc = {
        "schema_version": SCHEMA_VERSION,
        "status": "complete",
        "owner_uid": owner_uid,
        "owner_email": owner_email,
        "allowed_emails": allowed_emails,
        "run_id": run_id,
        "date": date_str,
        "created_at": now.isoformat(timespec="seconds"),
        "mode": mode,
        "language": language,
        "digest": manifest_digest,
        "articles": manifest_articles,
    }
    write_json_atomic_local(
        os.path.join(local_date_dir, f"manifest_{run_id}.json"),
        manifest_doc,
    )
    firestore_upsert_document(id_token, "manifests", manifest_doc_id, manifest_doc)
    print(f"  [COMMITTED]        manifests/{manifest_doc_id}")
    print(f"  [Accessible To]    {', '.join(allowed_emails)}")
    print(f"  [Local Readable]   {local_readable_dir}")
    print("=" * 65 + "\n")


def write_json_atomic_local(filepath: str, data: dict) -> tuple[str, int]:
    # Writes JSON via a temporary .tmp file and renames atomically; returns (sha256, size_bytes)
    raw_bytes = json.dumps(data, indent=2, ensure_ascii=False).encode("utf-8")
    tmp_path = filepath + ".tmp"
    with open(tmp_path, "wb") as f:
        f.write(raw_bytes)
    os.replace(tmp_path, filepath)
    sha256_hex = hashlib.sha256(raw_bytes).hexdigest()
    return sha256_hex, len(raw_bytes)

def sanitize_filename(title: str, max_length: int = 90) -> str:
    # Removes characters disallowed on Windows/Drive and trims trailing dots or spaces
    cleaned = re.sub(r'[\\/*?:"<>|\r\n]+', "", title)
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" .")
    cleaned = cleaned[:max_length].strip(" .") or "Untitled_Article"
    if cleaned.upper() in WINDOWS_RESERVED_NAMES:
        cleaned = f"article_{cleaned}"
    return cleaned + ".txt"

def write_text_atomic_local(filepath: str, content: str) -> tuple[str, int]:
    # Writes UTF-8 plain text via a .tmp file and replaces atomically; returns (sha256, size_bytes)
    raw_bytes = content.encode("utf-8")
    tmp_path = filepath + ".tmp"
    with open(tmp_path, "wb") as f:
        f.write(raw_bytes)
    os.replace(tmp_path, filepath)
    return hashlib.sha256(raw_bytes).hexdigest(), len(raw_bytes)

def make_article_id(url: str) -> str:
    # Generates a deterministic 8-character article ID from the normalized URL
    return hashlib.sha256(normalize_url(url).encode("utf-8")).hexdigest()[:8]

def format_readable_article_txt(art: dict, date_str: str, language: str) -> str:
    # Formats a single article as clean, un-wrapped plain text for Drive web/mobile preview
    treatment = art.get("treatment", "summarize")
    detail = art.get("detail_level", "normal")
    summary = (art.get("summary") or "").strip()

    header_lines = [
        f"TITLE: {art['title']}",
        f"SOURCE: {art['source_name']}",
        f"DATE: {art.get('pub_date', date_str)}",
        f"URL: {art['url']}",
        f"TREATMENT: {treatment.upper()}",
        f"LANGUAGE: {language}",
    ]
    if treatment == "summarize":
        header_lines.append(f"DETAIL LEVEL: {detail.upper()}")

    parts = [
        "\n".join(header_lines),
        "=" * 70,
    ]

    if summary:
        parts.append(f"\nSUMMARY\n{'-' * 70}\n{summary}")

    if treatment == "clean_only":
        body_label = "CLEANED FULL ARTICLE (NO SUMMARIZATION)"
    elif treatment == "keep_separate":
        body_label = "FULL ARTICLE (KEPT SEPARATE)"
    else:
        body_label = "FULL ORIGINAL ARTICLE"

    parts.append(f"\n{body_label}\n{'-' * 70}\n{art['content']}\n")
    return "\n".join(parts)

def format_readable_digest_txt(
    digest_payload: dict,
    article_by_id: dict[str, dict],
    date_str: str,
    run_id: str,
    language: str,
) -> str:
    # Formats the full-day digest (clusters + clean_only + keep_separate) as plain text
    lines = [
        "#" * 70,
        f"FULL-DAY NEWS DIGEST ({date_str})",
        f"RUN ID: {run_id} | LANGUAGE: {language}",
        "#" * 70,
    ]

    clusters = digest_payload.get("clusters", [])
    if clusters:
        for cluster in clusters:
            sources = cluster.get("source_articles", [])
            detail = cluster.get("detail_level", "normal").upper()
            lines.extend([
                "",
                "=" * 70,
                f"TOPIC CLUSTER {cluster['cluster_id']} ({len(sources)} article(s) | Detail: {detail})",
                "=" * 70,
                "",
                "CONSOLIDATED SUMMARY",
                "-" * 70,
                cluster.get("consolidated_summary", ""),
                "",
                "BASED ON SOURCES",
                "-" * 70,
            ])
            for src in sources:
                lines.append(f"- [{src['source_name']}] {src['title']} ({src['url']})")

    clean_only_ids = digest_payload.get("clean_only_ids", [])
    if clean_only_ids:
        lines.extend([
            "",
            "=" * 70,
            "CLEANED ARTICLES (NO SUMMARIZATION)",
            "=" * 70,
        ])
        for aid in clean_only_ids:
            art = article_by_id.get(aid)
            if not art:
                continue
            lines.extend([
                "",
                f"[{art['source_name']}] {art['title']}",
                f"URL: {art['url']}",
                "-" * 70,
                art["content"],
                "-" * 70,
            ])

    keep_separate_ids = digest_payload.get("keep_separate_ids", [])
    if keep_separate_ids:
        lines.extend([
            "",
            "=" * 70,
            "SEPARATE SOURCES (FULL TEXT, EXCLUDED FROM CLUSTERING)",
            "=" * 70,
        ])
        for aid in keep_separate_ids:
            art = article_by_id.get(aid)
            if not art:
                continue
            lines.extend([
                "",
                f"[{art['source_name']}] {art['title']}",
                f"URL: {art['url']}",
                "-" * 70,
                art["content"],
                "-" * 70,
            ])

    return "\n".join(lines) + "\n"

# =====================================================================
# TWO PROCESSING MODES
# =====================================================================
def run_individual_mode(articles: list[dict], language: str, word_limits: dict) -> list[dict]:
    # Processes each article independently and returns the list with summaries attached
    print("\n" + "=" * 65)
    print(" INDIVIDUAL ARTICLE MODE OUTPUT")
    print("=" * 65)

    for idx, art in enumerate(articles, start=1):
        art["article_id"] = make_article_id(art["url"])
        print("-" * 65)
        print(f"[{idx}/{len(articles)}] [{art['source_name']} | {art['treatment'].upper()}]")
        print(f"TITLE: {art['title']}")
        print(f"URL:   {art['url']}\n")

        if art["treatment"] == "summarize":
            detail = art.get("detail_level", "normal")
            target_words = word_limits.get(detail, word_limits["normal"])
            print(f"DETAIL LEVEL: {detail.upper()} (max {target_words} words)")
            summary = summarize_hierarchical(art["content"], language=language, max_words=target_words)
            art["summary"] = summary
            print("SUMMARY:")
            print(textwrap.indent(textwrap.fill(summary, width=72), "  "))
        else:
            art["summary"] = ""
            label = "CLEANED FULL ARTICLE" if art["treatment"] == "clean_only" else "FULL ARTICLE (KEPT SEPARATE)"
            print(f"{label}:")
            print(textwrap.indent(art["content"], "  "))
        print("-" * 65 + "\n")

    return articles

def run_full_day_digest_mode(articles: list[dict], language: str, word_limits: dict) -> tuple[list[dict], dict]:
    # Builds the clustered daily digest and returns (all_articles, digest_payload) for Drive delivery
    for a in articles:
        a["article_id"] = make_article_id(a["url"])
        a.setdefault("summary", "")

    to_cluster = [a for a in articles if a["treatment"] == "summarize"]
    clean_only = [a for a in articles if a["treatment"] == "clean_only"]
    keep_separate = [a for a in articles if a["treatment"] == "keep_separate"]

    today_str = datetime.now().strftime("%Y-%m-%d")
    print("\n" + "#" * 65)
    print(f" FULL-DAY NEWS DIGEST ({today_str}) | Language: {language}")
    print("#" * 65)

    digest_clusters = []

    # 1. Topic-Clustered Consolidated Summaries
    if to_cluster:
        clusters = run_clustering_with_evaluation(to_cluster)
        for c_idx, (_, group) in enumerate(clusters.items(), start=1):
            levels = [a.get("detail_level", "normal") for a in group]
            if "detailed" in levels:
                cluster_detail = "detailed"
            elif "normal" in levels:
                cluster_detail = "normal"
            else:
                cluster_detail = "brief"
            target_words = word_limits.get(cluster_detail, word_limits["normal"])

            print("=" * 65)
            print(f" TOPIC CLUSTER {c_idx} ({len(group)} article(s) | Detail: {cluster_detail.upper()}, max {target_words} words)")
            print("=" * 65)

            combined_text = "\n\n".join(
                f"SOURCE: {a['source_name']}\nTITLE: {a['title']}\nCONTENT:\n{a['content']}"
                for a in group
            )
            summary = summarize_hierarchical(
                combined_text,
                language=language,
                max_words=target_words,
                is_cluster=(len(group) > 1),
            )

            # Attach the summary to single-article clusters or store cluster summary on each member
            for a in group:
                a["summary"] = summary

            digest_clusters.append({
                "cluster_id": c_idx,
                "detail_level": cluster_detail,
                "consolidated_summary": summary,
                "source_articles": [
                    {
                        "article_id": a["article_id"],
                        "filename": f"art_{a['article_id']}.json",
                        "source_name": a["source_name"],
                        "title": a["title"],
                        "url": a["url"],
                    }
                    for a in group
                ],
            })

            print("\nCONSOLIDATED SUMMARY:")
            print(textwrap.indent(textwrap.fill(summary, width=72), "  "))

            print("\nBASED ON SOURCES:")
            for a in group:
                print(f"  - [{a['source_name']}] {a['title']} ({a['url']})")
            print()

    # 2. Clean-Only Sources (Unclustered, Unsummarized)
    if clean_only:
        print("\n" + "=" * 65)
        print(" CLEANED ARTICLES (NO SUMMARIZATION)")
        print("=" * 65)
        for a in clean_only:
            print(f"\n[{a['source_name']}] {a['title']}\nURL: {a['url']}\n")
            print(textwrap.indent(a["content"], "  "))
            print("-" * 65)

    # 3. Keep-Separate Sources (Included in Full, Outside Clusters)
    if keep_separate:
        print("\n" + "=" * 65)
        print(" SEPARATE SOURCES (FULL TEXT, EXCLUDED FROM CLUSTERING)")
        print("=" * 65)
        for a in keep_separate:
            print(f"\n[{a['source_name']}] {a['title']}\nURL: {a['url']}\n")
            print(textwrap.indent(a["content"], "  "))
            print("-" * 65)

    digest_payload = {
        "clusters": digest_clusters,
        "clean_only_ids": [a["article_id"] for a in clean_only],
        "keep_separate_ids": [a["article_id"] for a in keep_separate],
    }
    return articles, digest_payload


# =====================================================================
# PORTABLE USER CONFIGURATION (PREFERENCES, RULES, SOURCES)
# =====================================================================
def get_default_config() -> dict:
    # Returns the default portable configuration structure
    return {
        "preferences": {
            "language": "English",
            "word_limits": {
                "brief": 50,
                "normal": 100,
                "detailed": 180,
            },
            "shared_emails": [],
        },
        "schedule": {
            "enabled": False,
            "collect_mode": "interval",     # "interval" (every N hours) or "times" (specific HH:MM list)
            "collect_interval_hours": 2,    # Default: every 2 hours
            "collect_times": ["00:30", "06:00", "17:00"],
            "digest_times": ["23:59"],
            "auto_sync_firebase": True,
        },
        "interest_rules": [
            {
                "id": 1,
                "enabled": True,
                "text": "Skip sports match reports and results, unless a sports figure is involved in a non-sports issue like a crime or business deal.",
            },
            {
                "id": 2,
                "enabled": True,
                "text": "Only brief mentions of celebrity or entertainment news.",
            },
        ],
        "sources": load_sources() if os.path.exists(SOURCES_FILE) else [],
    }

def load_user_config() -> dict:
    # Loads the unified config file, creating it with defaults if missing
    if not os.path.exists(CONFIG_FILE):
        cfg = get_default_config()
        save_user_config(cfg)
        return cfg
    with open(CONFIG_FILE, "r", encoding="utf-8") as f:
        return json.load(f)

def save_user_config(cfg: dict):
    # Saves all user settings, rules, and sources to a single portable JSON file
    with open(CONFIG_FILE, "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2, ensure_ascii=False)
    # Keep sources.json in sync for backward compatibility
    if "sources" in cfg:
        save_sources(cfg["sources"])

def export_config_backup():
    # Exports the portable configuration to a user-specified path
    dest = input("Enter backup file path (default: news_config_backup.json): ").strip()
    if not dest:
        dest = "news_config_backup.json"
    cfg = load_user_config()
    cfg["sources"] = load_sources()
    save_user_config(cfg)
    shutil.copyfile(CONFIG_FILE, dest)
    print(f"  Backup exported to '{dest}'. You can copy this file to another laptop.")

def import_config_backup():
    # Imports a portable configuration file from another laptop
    src = input("Enter backup file path to import: ").strip()
    if not src or not os.path.exists(src):
        print("  File not found.")
        return
    try:
        with open(src, "r", encoding="utf-8") as f:
            imported = json.load(f)
        if "preferences" not in imported or "interest_rules" not in imported:
            print("  Invalid configuration file format.")
            return
        save_user_config(imported)
        print("  Configuration, rules, and sources restored successfully.")
    except Exception as e:
        print(f"  Import failed: {e}")

# =====================================================================
# CONDITIONAL INTEREST RULE CLASSIFIER
# =====================================================================
def evaluate_article_rules(title: str, content: str, rules: list[dict]) -> dict:
    # Evaluates an article against active plain-language rules using the local LLM.
    # Returns: {"action": "include"|"skip"|"brief"|"detailed", "matched_rule_id": int|None, "reason": str}
    active_rules = [r for r in rules if r.get("enabled", True)]
    if not active_rules:
        return {"action": "normal", "matched_rule_id": None, "reason": "No active rules."}

    rules_block = "\n".join(f"Rule {r['id']}: {r['text']}" for r in active_rules)

    system_prompt = (
        "You are a strict news filter classifier. Evaluate the article against the user's rules, "
        "paying close attention to conditional exceptions (such as 'unless', 'except', 'only if'). "
        "Note: If a rule says 'only brief mentions of X', that means whenever an article is about X, "
        "you must choose 'brief' (do not look for whether X was mentioned briefly in the text).\n"
        "Choose ONE action:\n"
        "- 'skip': if a rule says to skip/exclude this article and no exception applies.\n"
        "- 'brief': if a rule asks for only a brief mention or short summary for this topic.\n"
        "- 'detailed': if a rule says to emphasize, prioritize, or always include in detail.\n"
        "- 'normal': if the article is NOT about any topic restricted or modified by the rules, "
        "or if an exception overrides a skip rule.\n"
        "Respond ONLY with valid JSON in this exact format:\n"
        '{"action": "normal", "matched_rule_id": null, "reason": "one short sentence"}'
    )

    user_prompt = (
        f"USER RULES:\n{rules_block}\n\n"
        f"ARTICLE TITLE: {title}\n"
        f"ARTICLE LEAD: {content[:600]}\n\n"
        "Return ONLY the JSON object."
    )

    try:
        response = client.chat.completions.create(
            model=LOCAL_MODEL,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.0,
            max_tokens=120,
        )
        raw = response.choices[0].message.content.strip()

        # Extract JSON block even if the model wraps it in text or backticks
        match = re.search(r"\{.*\}", raw, re.DOTALL)
        if not match:
            return {"action": "normal", "matched_rule_id": None, "reason": "Fallback (non-JSON output)."}

        result = json.loads(match.group(0))
        action = str(result.get("action", "normal")).lower().strip()
        if action not in ("skip", "brief", "normal", "detailed"):
            action = "normal"

        return {
            "action": action,
            "matched_rule_id": result.get("matched_rule_id"),
            "reason": str(result.get("reason", "")).strip(),
        }
    except Exception as e:
        return {"action": "normal", "matched_rule_id": None, "reason": f"Fallback ({e})."}

def apply_interest_rules(articles: list[dict], rules: list[dict]) -> tuple[list[dict], list[dict]]:
    # Classifies all collected articles, returning (kept_articles, skipped_articles)
    kept, skipped = [], []
    active_rules = [r for r in rules if r.get("enabled", True)]

    if not active_rules:
        for a in articles:
            a["detail_level"] = "normal"
            a["rule_decision"] = {"action": "normal", "matched_rule_id": None, "reason": "No active rules."}
        return articles, []

    print(f"\nEvaluating {len(articles)} article(s) against {len(active_rules)} interest rule(s)...")
    for a in articles:
        # Sources marked keep_separate bypass interest filtering
        if a.get("treatment") == "keep_separate":
            a["detail_level"] = "normal"
            a["rule_decision"] = {"action": "normal", "matched_rule_id": None, "reason": "Source marked keep_separate."}
            kept.append(a)
            continue

        decision = evaluate_article_rules(a["title"], a["content"], active_rules)
        a["rule_decision"] = decision
        a["detail_level"] = decision["action"]

        if decision["action"] == "skip":
            skipped.append(a)
        else:
            kept.append(a)

    return kept, skipped

def print_filter_audit(kept: list[dict], skipped: list[dict], rules: list[dict]):
    # Prints a transparent report of which rules skipped or modified articles
    rule_lookup = {r["id"]: r["text"] for r in rules}
    print("\n" + "=" * 65)
    print(f" INTEREST FILTER AUDIT | Kept: {len(kept)} | Skipped: {len(skipped)}")
    print("=" * 65)

    if skipped:
        print(" SKIPPED ARTICLES:")
        for a in skipped:
            dec = a["rule_decision"]
            rid = dec.get("matched_rule_id")
            rtext = rule_lookup.get(rid, "Unknown rule")
            print(f"  - {a['title'][:65]}")
            print(f"    Matched Rule #{rid}: {rtext}")
            print(f"    Reason: {dec.get('reason')}")
    else:
        print("  No articles were skipped.")

    adjusted = [a for a in kept if a.get("detail_level") in ("brief", "detailed")]
    if adjusted:
        print("\n DETAIL-ADJUSTED ARTICLES:")
        for a in adjusted:
            dec = a["rule_decision"]
            print(f"  - [{a['detail_level'].upper()}] {a['title'][:65]} (Rule #{dec.get('matched_rule_id')}: {dec.get('reason')})")
    print("=" * 65 + "\n")

# =====================================================================
# INTEREST RULES & PREFERENCES MENU
# =====================================================================
def manage_interests_menu():
    # Interactive CLI to view, edit, test, and back up interest rules and preferences
    while True:
        cfg = load_user_config()
        prefs = cfg["preferences"]
        limits = prefs["word_limits"]
        rules = cfg["interest_rules"]

        print("\n" + "=" * 65)
        print(" TOPICS, INTEREST RULES & PORTABLE SETTINGS")
        print("=" * 65)
        print(f" Default Language : {prefs['language']}")
        print(f" Word Limits      : Brief={limits['brief']} | Normal={limits['normal']} | Detailed={limits['detailed']}")
        print("\n Active & Saved Rules:")
        if not rules:
            print("  (No rules configured.)")
        else:
            for r in rules:
                status = "ON " if r.get("enabled", True) else "OFF"
                print(f"  [{r['id']}] ({status}) {r['text']}")

        print("\nOptions:")
        print("  (a) Add rule        | (e) Edit rule      | (t) Toggle ON/OFF")
        print("  (d) Delete rule     | (test) Test rules  | (p) Edit language & word limits")
        print("  (exp) Export backup | (imp) Import backup | (b) Back")
        cmd = input("Select: ").strip().lower()

        if cmd == "a":
            text = input("  Enter plain-language rule: ").strip()
            if text:
                next_id = max((r["id"] for r in rules), default=0) + 1
                rules.append({"id": next_id, "enabled": True, "text": text})
                save_user_config(cfg)
                print(f"  Added Rule #{next_id}.")

        elif cmd == "e" and rules:
            try:
                rid = int(input("  Enter Rule ID to edit: ").strip())
                for r in rules:
                    if r["id"] == rid:
                        print(f"  Current: {r['text']}")
                        new_text = input("  New text: ").strip()
                        if new_text:
                            r["text"] = new_text
                            save_user_config(cfg)
                            print("  Rule updated.")
                        break
            except ValueError:
                print("  Invalid ID.")

        elif cmd == "t" and rules:
            try:
                rid = int(input("  Enter Rule ID to toggle ON/OFF: ").strip())
                for r in rules:
                    if r["id"] == rid:
                        r["enabled"] = not r.get("enabled", True)
                        save_user_config(cfg)
                        print(f"  Rule #{rid} is now {'ON' if r['enabled'] else 'OFF'}.")
                        break
            except ValueError:
                print("  Invalid ID.")

        elif cmd == "d" and rules:
            try:
                rid = int(input("  Enter Rule ID to delete: ").strip())
                cfg["interest_rules"] = [r for r in rules if r["id"] != rid]
                save_user_config(cfg)
                print(f"  Deleted Rule #{rid}.")
            except ValueError:
                print("  Invalid ID.")

        elif cmd == "test":
            sample_input = input("  Enter Article URL or Test Title: ").strip()
            if not sample_input:
                continue

            if sample_input.startswith(("http://", "https://")):
                print("  Fetching article content from URL...")
                with sync_playwright() as p:
                    browser, context = create_browser_context(p, headless=True)
                    page = context.new_page()
                    article_text, _, error = fetch_and_validate_article(page, sample_input)
                    sample_title = page.title() or sample_input
                    browser.close()

                if error or not article_text:
                    print(f"  Could not fetch article: {error}")
                    continue
                sample_lead = article_text
                print(f"  Fetched Title: {sample_title}")
            else:
                sample_title = sample_input
                sample_lead = input("  Test Article Snippet (optional): ").strip()

            print("  Evaluating with local LLM...")
            dec = evaluate_article_rules(sample_title, sample_lead, rules)
            print(f"\n  -> DECISION : {dec['action'].upper()}")
            print(f"  -> RULE ID  : {dec['matched_rule_id']}")
            print(f"  -> REASON   : {dec['reason']}")

        elif cmd == "p":
            lang, normal_w = get_summary_preferences()
            brief_in = input(f"  Brief summary max words (current {limits['brief']}): ").strip()
            det_in = input(f"  Detailed summary max words (current {limits['detailed']}): ").strip()
            prefs["language"] = lang
            limits["normal"] = normal_w
            if brief_in.isdigit() and int(brief_in) > 0:
                limits["brief"] = int(brief_in)
            if det_in.isdigit() and int(det_in) > 0:
                limits["detailed"] = int(det_in)
            save_user_config(cfg)
            print("  Preferences saved.")

        elif cmd == "exp":
            export_config_backup()

        elif cmd == "imp":
            import_config_backup()

        elif cmd == "b":
            break

# =====================================================================
# SCHEDULER LOGGING, OVERLAP LOCK & WINDOWS TASK SCHEDULER MANAGER
# =====================================================================
def get_scheduler_logger() -> logging.Logger:
    logger = logging.getLogger("local_ai_news_scheduler")
    if not logger.handlers:
        logger.setLevel(logging.INFO)
        fh = logging.FileHandler(SCHEDULER_LOG_FILE, encoding="utf-8")
        fh.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s"))
        logger.addHandler(fh)
    return logger

def log_info(msg: str):
    print(msg)
    get_scheduler_logger().info(msg)

def is_pid_running_windows(pid: int) -> bool:
    # Checks whether a PID from an existing lockfile is still active on Windows
    try:
        res = subprocess.run(
            ["tasklist", "/FI", f"PID eq {pid}", "/NH"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        return str(pid) in res.stdout
    except Exception:
        return False

class PipelineLock:
    # Atomic lockfile preventing overlapping scheduled or manual pipeline runs
    def __init__(self, task_name: str, lock_path: str = LOCK_FILE):
        self.task_name = task_name
        self.lock_path = lock_path
        self.acquired = False

    def __enter__(self) -> bool:
        for _ in range(2):
            try:
                fd = os.open(self.lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                payload = {
                    "pid": os.getpid(),
                    "task": self.task_name,
                    "started_at": datetime.now().isoformat(timespec="seconds"),
                }
                with os.fdopen(fd, "w", encoding="utf-8") as f:
                    json.dump(payload, f)
                self.acquired = True
                return True
            except FileExistsError:
                # Inspect existing lock to see if the process is still alive or crashed
                try:
                    with open(self.lock_path, "r", encoding="utf-8") as f:
                        existing = json.load(f)
                    old_pid = int(existing.get("pid", -1))
                    if old_pid > 0 and is_pid_running_windows(old_pid):
                        log_info(
                            f"[SKIP] Another run ('{existing.get('task')}', PID {old_pid}) "
                            f"is already in progress. Avoiding overlap."
                        )
                        return False
                except Exception:
                    pass
                # Stale lock from an interrupted/crashed run: remove and retry once
                try:
                    os.remove(self.lock_path)
                    log_info("[LOCK] Cleared stale lockfile from a previous interrupted run.")
                except OSError:
                    return False
        return False

    def __exit__(self, exc_type, exc_val, exc_tb):
        if self.acquired and os.path.exists(self.lock_path):
            try:
                os.remove(self.lock_path)
            except OSError:
                pass

def parse_hhmm_list(raw: str) -> list[str]:
    # Parses comma-separated 24-hour times like "00:30, 06:00, 17:00"
    valid = []
    for item in raw.split(","):
        token = item.strip()
        if re.fullmatch(r"(?:[01]\d|2[0-3]):[0-5]\d", token):
            valid.append(token)
    return sorted(set(valid))

def build_task_scheduler_xml(
    description: str,
    cli_flag: str,
    mode: str,
    interval_hours: int = 2,
    times: list[str] | None = None,
) -> str:
    # Builds Windows Task Scheduler XML with catch-up on wake (StartWhenAvailable)
    # and overlap protection (MultipleInstancesPolicy=IgnoreNew).
    python_exe = sys.executable
    script_path = os.path.abspath(__file__)
    work_dir = os.path.dirname(script_path)
    today_date = datetime.now().strftime("%Y-%m-%d")

    triggers_xml = []
    if mode == "interval":
        hours = max(1, min(23, int(interval_hours)))
        triggers_xml.append(f"""    <CalendarTrigger>
      <Repetition>
        <Interval>PT{hours}H</Interval>
        <Duration>P1D</Duration>
        <StopAtDurationEnd>false</StopAtDurationEnd>
      </Repetition>
      <StartBoundary>{today_date}T00:00:00</StartBoundary>
      <Enabled>true</Enabled>
      <ScheduleByDay>
        <DaysInterval>1</DaysInterval>
      </ScheduleByDay>
    </CalendarTrigger>""")
    else:
        for hhmm in (times or ["08:00"]):
            triggers_xml.append(f"""    <CalendarTrigger>
      <StartBoundary>{today_date}T{hhmm}:00</StartBoundary>
      <Enabled>true</Enabled>
      <ScheduleByDay>
        <DaysInterval>1</DaysInterval>
      </ScheduleByDay>
    </CalendarTrigger>""")

    joined_triggers = "\n".join(triggers_xml)

    # Escape XML entities in paths
    esc = lambda s: s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    return f"""<?xml version="1.0" encoding="UTF-16"?>
    <Task version="1.2" xmlns="http://schemas.microsoft.com/windows/2004/02/mit/task">
    <RegistrationInfo>
        <Description>{esc(description)}</Description>
    </RegistrationInfo>
    <Triggers>
    {joined_triggers}
    </Triggers>
    <Principals>
        <Principal id="Author">
        <LogonType>InteractiveToken</LogonType>
        <RunLevel>LeastPrivilege</RunLevel>
        </Principal>
    </Principals>
    <Settings>
        <MultipleInstancesPolicy>IgnoreNew</MultipleInstancesPolicy>
        <DisallowStartIfOnBatteries>false</DisallowStartIfOnBatteries>
        <StopIfGoingOnBatteries>false</StopIfGoingOnBatteries>
        <AllowHardTerminate>true</AllowHardTerminate>
        <StartWhenAvailable>true</StartWhenAvailable>
        <RunOnlyIfNetworkAvailable>true</RunOnlyIfNetworkAvailable>
        <IdleSettings>
        <StopOnIdleEnd>false</StopOnIdleEnd>
        <RestartOnIdle>false</RestartOnIdle>
        </IdleSettings>
        <AllowStartOnDemand>true</AllowStartOnDemand>
        <Enabled>true</Enabled>
        <Hidden>false</Hidden>
        <RunOnlyIfIdle>false</RunOnlyIfIdle>
        <WakeToRun>false</WakeToRun>
        <ExecutionTimeLimit>PT2H</ExecutionTimeLimit>
        <Priority>7</Priority>
    </Settings>
    <Actions Context="Author">
        <Exec>
        <Command>{esc(python_exe)}</Command>
        <Arguments>"{esc(script_path)}" {cli_flag}</Arguments>
        <WorkingDirectory>{esc(work_dir)}</WorkingDirectory>
        </Exec>
    </Actions>
    </Task>
    """

def register_windows_task(task_name: str, xml_content: str):
    # Imports the XML definition into Windows Task Scheduler (overwrites if existing)
    with tempfile.NamedTemporaryFile(mode="w", suffix=".xml", delete=False, encoding="utf-16") as tf:
        tf.write(xml_content)
        xml_path = tf.name
    try:
        res = subprocess.run(
            ["schtasks", "/Create", "/TN", task_name, "/XML", xml_path, "/F"],
            capture_output=True,
            text=True,
        )
        if res.returncode != 0:
            raise RuntimeError(res.stderr.strip() or res.stdout.strip())
    finally:
        if os.path.exists(xml_path):
            os.remove(xml_path)

def delete_windows_task(task_name: str):
    subprocess.run(
        ["schtasks", "/Delete", "/TN", task_name, "/F"],
        capture_output=True,
        text=True,
    )

def apply_windows_schedules(cfg: dict):
    # Registers both AutoCollect and AutoDigest tasks based on user_config.json
    sched = cfg.setdefault("schedule", get_default_config()["schedule"])

    collect_xml = build_task_scheduler_xml(
        description="Local AI News Aggregator - Automatic Article Collection",
        cli_flag="--auto-collect",
        mode=sched.get("collect_mode", "interval"),
        interval_hours=sched.get("collect_interval_hours", 2),
        times=sched.get("collect_times", ["00:30", "06:00", "17:00"]),
    )
    register_windows_task(TASK_COLLECT_NAME, collect_xml)

    digest_times = sched.get("digest_times") or ["08:00", "19:00"]
    digest_xml = build_task_scheduler_xml(
        description="Local AI News Aggregator - Incremental Daily Digest",
        cli_flag="--auto-digest",
        mode="times",
        times=digest_times,
    )
    register_windows_task(TASK_DIGEST_NAME, digest_xml)

    sched["enabled"] = True
    save_user_config(cfg)
    log_info(f"[SCHEDULER] Registered '{TASK_COLLECT_NAME}' and '{TASK_DIGEST_NAME}' in Windows Task Scheduler.")

# =====================================================================
# RESUMABLE COLLECTION & INCREMENTAL DAILY DIGEST PIPELINE
# =====================================================================
def get_text_embedding_bge(text: str) -> list[float] | None:
    # Gets a multilingual bge-m3 embedding from local Ollama
    try:
        resp = requests.post(
            f"{OLLAMA_BASE_URL}/api/embeddings",
            json={"model": EMBED_MODEL, "prompt": text[:1200]},
            timeout=60,
        )
        if resp.status_code == 200:
            emb = resp.json().get("embedding")
            if emb:
                return emb
    except Exception:
        pass
    return None

def cosine_distance(v1: list[float], v2: list[float]) -> float:
    dot = sum(a * b for a, b in zip(v1, v2))
    n1 = math.sqrt(sum(a * a for a in v1))
    n2 = math.sqrt(sum(b * b for b in v2))
    if n1 == 0 or n2 == 0:
        return 1.0
    return 1.0 - (dot / (n1 * n2))

def average_embeddings(existing_emb: list[float], existing_count: int, new_emb: list[float]) -> list[float]:
    total = existing_count + 1
    return [(e * existing_count + n) / total for e, n in zip(existing_emb, new_emb)]

def verify_cluster_merge_llm(cluster_summary: str, new_article: dict) -> bool:
    # LLM verification gate preventing false merges into an existing daily cluster
    prompt = (
        "Decide if the NEW ARTICLE reports on the SAME specific news event or story "
        "as the EXISTING CLUSTER SUMMARY.\n"
        f"EXISTING CLUSTER SUMMARY:\n{cluster_summary[:800]}\n\n"
        f"NEW ARTICLE TITLE: {new_article['title']}\n"
        f"NEW ARTICLE LEAD: {new_article['content'][:600]}\n\n"
        "Respond ONLY with YES or NO."
    )
    try:
        resp = requests.post(
            f"{OLLAMA_BASE_URL}/api/generate",
            json={"model": LOCAL_MODEL, "prompt": prompt, "stream": False},
            timeout=60,
        )
        if resp.status_code == 200:
            answer = resp.json().get("response", "").strip().upper()
            return answer.startswith("YES")
    except Exception:
        pass
    return False

def save_scraped_article_checkpoint(conn, date_str: str, art: dict):
    # Persists a newly scraped article immediately so interruptions lose nothing
    art_id = art.get("article_id") or make_article_id(art["url"])
    now_iso = datetime.now().isoformat(timespec="seconds")
    conn.execute(
        """
        INSERT OR IGNORE INTO daily_articles
        (date, article_id, url, title, source_name, pub_date, treatment, content, status, created_at, updated_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'scraped', ?, ?)
        """,
        (
            date_str,
            art_id,
            art["url"],
            art["title"],
            art["source_name"],
            art.get("pub_date", date_str),
            art["treatment"],
            art["content"],
            now_iso,
            now_iso,
        ),
    )
    conn.commit()

def evaluate_pending_scraped_articles(conn, date_str: str, rules: list[dict]) -> int:
    # Evaluates ONLY rows still in status='scraped' and commits each decision immediately
    cur = conn.cursor()
    rows = cur.execute(
        """
        SELECT article_id, title, content, treatment
        FROM daily_articles
        WHERE date = ? AND status = 'scraped'
        """,
        (date_str,),
    ).fetchall()

    evaluated = 0
    for art_id, title, content, treatment in rows:
        if rules:
            dec = evaluate_article_rules(title, content, rules)
            action = dec.get("action", "normal")
            reason = dec.get("reason", "")
        else:
            action = "normal"
            reason = "No active rules"

        new_status = "skipped" if action == "skip" else "ready"
        detail = action if action in ("brief", "normal", "detailed") else "normal"

        conn.execute(
            """
            UPDATE daily_articles
            SET status = ?, detail_level = ?, filter_reason = ?, updated_at = ?
            WHERE date = ? AND article_id = ?
            """,
            (new_status, detail, reason, datetime.now().isoformat(timespec="seconds"), date_str, art_id),
        )
        conn.commit()
        evaluated += 1
        log_info(f"  [Rule Check] {art_id} -> {new_status.upper()} ({detail}): {title[:55]}")
    return evaluated

def load_daily_digest_state(conn, date_str: str, language: str) -> dict:
    row = conn.execute(
        "SELECT digest_json FROM daily_digests WHERE date = ?",
        (date_str,),
    ).fetchone()
    if row:
        return json.loads(row[0])
    return {
        "date": date_str,
        "language": language,
        "clusters": [],
        "clean_only_ids": [],
        "keep_separate_ids": [],
    }

def save_daily_digest_state(conn, date_str: str, language: str, digest_state: dict):
    now_iso = datetime.now().isoformat(timespec="seconds")
    conn.execute(
        """
        INSERT INTO daily_digests (date, language, digest_json, updated_at)
        VALUES (?, ?, ?, ?)
        ON CONFLICT(date) DO UPDATE SET
            language = excluded.language,
            digest_json = excluded.digest_json,
            updated_at = excluded.updated_at
        """,
        (date_str, language, json.dumps(digest_state, ensure_ascii=False), now_iso),
    )
    conn.commit()

def mark_articles_digested(conn, date_str: str, updates: list[tuple[str, str]]):
    # updates = [(article_id, summary_text), ...]
    now_iso = datetime.now().isoformat(timespec="seconds")
    for art_id, summary_text in updates:
        conn.execute(
            """
            UPDATE daily_articles
            SET status = 'digested', summary = ?, updated_at = ?
            WHERE date = ? AND article_id = ?
            """,
            (summary_text, now_iso, date_str, art_id),
        )
    conn.commit()

def run_resumable_collection(conn):
    # Automated/manual collection phase: scrapes one source at a time and checkpoints each article
    with PipelineLock("auto_collect") as locked:
        if not locked:
            return

        date_str = datetime.now().strftime("%Y-%m-%d")
        sources = load_sources()
        if not sources:
            log_info("[COLLECT] No news sources configured. Skipping.")
            return

        cfg = load_user_config()
        rules = cfg.get("interest_rules", [])

        log_info(f"[COLLECT] Starting collection for {date_str} across {len(sources)} source(s)...")
        total_saved = 0

        # Scrape one source at a time so an interruption mid-run never loses prior sources
        for src in sources:
            try:
                found = collect_articles_from_sources(conn, [src], headless=False)
                for art in found:
                    save_scraped_article_checkpoint(conn, date_str, art)
                    total_saved += 1
            except Exception as e:
                log_info(f"[COLLECT] Source '{src.get('name', src.get('url'))}' error: {e}")

        # Resume/complete rule evaluation for all 'scraped' articles from today
        evaluated = evaluate_pending_scraped_articles(conn, date_str, rules)
        log_info(f"[COLLECT] Complete. Newly scraped: {total_saved} | Rule-evaluated: {evaluated}")

def run_incremental_daily_digest(conn, interactive: bool = False):
    # Updates today's digest incrementally using only newly collected ('ready') articles.
    # Commits after every cluster so interrupted runs resume without reprocessing completed items.
    with PipelineLock("auto_digest") as locked:
        if not locked:
            return

        date_str = datetime.now().strftime("%Y-%m-%d")
        cfg = load_user_config()
        language = cfg["preferences"]["language"]
        word_limits = cfg["preferences"]["word_limits"]
        rules = cfg.get("interest_rules", [])

        # Finish any leftover scraped articles that were interrupted before rule evaluation
        evaluate_pending_scraped_articles(conn, date_str, rules)

        rows = conn.execute(
            """
            SELECT article_id, url, title, source_name, pub_date, treatment, content, detail_level
            FROM daily_articles
            WHERE date = ? AND status = 'ready'
            ORDER BY created_at ASC
            """,
            (date_str,),
        ).fetchall()

        if not rows:
            log_info(f"[DIGEST] No new unprocessed articles for {date_str}. Digest is already up to date.")
            return

        pending_articles = [
            {
                "article_id": r[0],
                "url": r[1],
                "title": r[2],
                "source_name": r[3],
                "pub_date": r[4],
                "treatment": r[5],
                "content": r[6],
                "detail_level": r[7] or "normal",
                "summary": "",
            }
            for r in rows
        ]

        digest_state = load_daily_digest_state(conn, date_str, language)
        existing_clusters = digest_state["clusters"]
        log_info(
            f"[DIGEST] Incremental update for {date_str}: {len(pending_articles)} new article(s), "
            f"{len(existing_clusters)} existing cluster(s)."
        )

        # 1. Attach new clean_only and keep_separate articles immediately (no LLM needed)
        clean_only_new = [a for a in pending_articles if a["treatment"] == "clean_only"]
        keep_sep_new = [a for a in pending_articles if a["treatment"] == "keep_separate"]

        if clean_only_new or keep_sep_new:
            for a in clean_only_new:
                if a["article_id"] not in digest_state["clean_only_ids"]:
                    digest_state["clean_only_ids"].append(a["article_id"])
            for a in keep_sep_new:
                if a["article_id"] not in digest_state["keep_separate_ids"]:
                    digest_state["keep_separate_ids"].append(a["article_id"])
            save_daily_digest_state(conn, date_str, language, digest_state)
            mark_articles_digested(
                conn,
                date_str,
                [(a["article_id"], "") for a in (clean_only_new + keep_sep_new)],
            )

        # 2. Incrementally merge or cluster new 'summarize' articles
        to_summarize = [a for a in pending_articles if a["treatment"] == "summarize"]
        unmatched_new = []
        detail_rank = {"brief": 1, "normal": 2, "detailed": 3}

        for art in to_summarize:
            lead_text = f"{art['title']}\n{art['content'][:800]}"
            art_emb = get_text_embedding_bge(lead_text)
            art["_embedding"] = art_emb

            matched_cluster = None
            if art_emb and existing_clusters:
                best_dist = 999.0
                best_cluster = None
                for cl in existing_clusters:
                    c_emb = cl.get("centroid_embedding")
                    if not c_emb:
                        continue
                    dist = cosine_distance(art_emb, c_emb)
                    if dist < best_dist:
                        best_dist = dist
                        best_cluster = cl

                if best_cluster and best_dist <= INCREMENTAL_MERGE_MAX_DIST:
                    if verify_cluster_merge_llm(best_cluster["consolidated_summary"], art):
                        matched_cluster = best_cluster

            if matched_cluster is not None:
                # Incrementally update ONLY this matching cluster
                old_rank = detail_rank.get(matched_cluster.get("detail_level", "normal"), 2)
                new_rank = detail_rank.get(art["detail_level"], 2)
                cluster_detail = art["detail_level"] if new_rank > old_rank else matched_cluster["detail_level"]
                target_words = word_limits.get(cluster_detail, word_limits["normal"])

                merged_input = (
                    f"EXISTING CONSOLIDATED SUMMARY:\n{matched_cluster['consolidated_summary']}\n\n"
                    f"NEW UPDATE ARTICLE:\nSOURCE: {art['source_name']}\n"
                    f"TITLE: {art['title']}\nCONTENT:\n{art['content']}"
                )
                updated_summary = summarize_hierarchical(
                    merged_input,
                    language=language,
                    max_words=target_words,
                    is_cluster=True,
                )

                prev_count = len(matched_cluster["source_articles"])
                matched_cluster["detail_level"] = cluster_detail
                matched_cluster["consolidated_summary"] = updated_summary
                matched_cluster["source_articles"].append({
                    "article_id": art["article_id"],
                    "filename": f"art_{art['article_id']}.json",
                    "source_name": art["source_name"],
                    "title": art["title"],
                    "url": art["url"],
                })
                if art_emb and matched_cluster.get("centroid_embedding"):
                    matched_cluster["centroid_embedding"] = average_embeddings(
                        matched_cluster["centroid_embedding"], prev_count, art_emb
                    )

                # Checkpoint immediately so this merge is never redone if interrupted
                save_daily_digest_state(conn, date_str, language, digest_state)
                mark_articles_digested(conn, date_str, [(art["article_id"], updated_summary)])
                log_info(
                    f"  [Merged] Added '{art['title'][:50]}' into existing Cluster {matched_cluster['cluster_id']}."
                )
            else:
                unmatched_new.append(art)

        # 3. Cluster & summarize only the remaining unmatched new articles (checkpointing per cluster)
        if unmatched_new:
            next_cid = max((c["cluster_id"] for c in existing_clusters), default=0) + 1
            new_clusters = run_clustering_with_evaluation(unmatched_new)

            for _, group in new_clusters.items():
                levels = [a.get("detail_level", "normal") for a in group]
                cluster_detail = (
                    "detailed" if "detailed" in levels
                    else "normal" if "normal" in levels
                    else "brief"
                )
                target_words = word_limits.get(cluster_detail, word_limits["normal"])

                combined_text = "\n\n".join(
                    f"SOURCE: {a['source_name']}\nTITLE: {a['title']}\nCONTENT:\n{a['content']}"
                    for a in group
                )
                summary = summarize_hierarchical(
                    combined_text,
                    language=language,
                    max_words=target_words,
                    is_cluster=(len(group) > 1),
                )

                # Compute centroid embedding for future same-day incremental merges
                valid_embs = [a["_embedding"] for a in group if a.get("_embedding")]
                centroid = None
                if valid_embs:
                    dims = len(valid_embs[0])
                    centroid = [sum(e[i] for e in valid_embs) / len(valid_embs) for i in range(dims)]

                existing_clusters.append({
                    "cluster_id": next_cid,
                    "detail_level": cluster_detail,
                    "consolidated_summary": summary,
                    "centroid_embedding": centroid,
                    "source_articles": [
                        {
                            "article_id": a["article_id"],
                            "filename": f"art_{a['article_id']}.json",
                            "source_name": a["source_name"],
                            "title": a["title"],
                            "url": a["url"],
                        }
                        for a in group
                    ],
                })

                # Checkpoint immediately after finishing each new cluster
                save_daily_digest_state(conn, date_str, language, digest_state)
                mark_articles_digested(conn, date_str, [(a["article_id"], summary) for a in group])
                log_info(f"  [New Cluster {next_cid}] Summarized {len(group)} article(s).")
                next_cid += 1

        # 4. Build full day's clean payload (without internal embedding vectors) and sync to Firebase
        all_digested_rows = conn.execute(
            """
            SELECT article_id, url, title, source_name, pub_date, treatment, content, detail_level, summary
            FROM daily_articles
            WHERE date = ? AND status = 'digested'
            ORDER BY created_at ASC
            """,
            (date_str,),
        ).fetchall()

        all_digested_articles = [
            {
                "article_id": r[0],
                "url": r[1],
                "title": r[2],
                "source_name": r[3],
                "pub_date": r[4],
                "treatment": r[5],
                "content": r[6],
                "detail_level": r[7] or "normal",
                "summary": r[8] or "",
            }
            for r in all_digested_rows
        ]

        clean_clusters = [
            {k: v for k, v in c.items() if k != "centroid_embedding"}
            for c in digest_state["clusters"]
        ]
        digest_payload = {
            "clusters": clean_clusters,
            "clean_only_ids": digest_state["clean_only_ids"],
            "keep_separate_ids": digest_state["keep_separate_ids"],
        }

        if cfg.get("schedule", {}).get("auto_sync_firebase", True):
            try:
                deliver_session_to_firebase(
                    cfg=cfg,
                    mode="full_day_digest",
                    language=language,
                    processed_articles=all_digested_articles,
                    digest_payload=digest_payload,
                    interactive=interactive,
                )
            except Exception as e:
                log_info(f"[DIGEST] Firebase sync skipped/failed (local digest saved): {e}")

        log_info(f"[DIGEST] Incremental daily digest updated ({len(clean_clusters)} total cluster(s)).")

def manage_schedule_menu(conn):
    while True:
        cfg = load_user_config()
        sched = cfg.setdefault("schedule", get_default_config()["schedule"])

        c_mode = sched.get("collect_mode", "interval")
        c_desc = (
            f"Every {sched.get('collect_interval_hours', 2)} hour(s)"
            if c_mode == "interval"
            else ", ".join(sched.get("collect_times", []))
        )
        d_desc = ", ".join(sched.get("digest_times", ["08:00", "19:00"]))

        print("\n" + "=" * 65)
        print(" AUTOMATIC & SCHEDULED GENERATION (WINDOWS TASK SCHEDULER)")
        print("=" * 65)
        print(f"  Status              : {'ENABLED' if sched.get('enabled') else 'DISABLED'}")
        print(f"  Collection Schedule : {c_desc}")
        print(f"  Digest Schedule     : {d_desc}")
        print(f"  Auto-Sync Firebase  : {'ON' if sched.get('auto_sync_firebase', True) else 'OFF'}")
        print("-" * 65)
        print("  1. Set Collection Schedule (every N hours OR custom times)")
        print("  2. Set Daily Digest Schedule (one or multiple times per day)")
        print("  3. Enable / Update Tasks in Windows Task Scheduler")
        print("  4. Disable / Remove Scheduled Tasks")
        print("  5. Manual Run: Collect Articles Now (Resumable)")
        print("  6. Manual Run: Update Today's Digest Incrementally Now")
        print("  7. Manual Run: Collect + Incremental Digest Now")
        print("  8. View Task Status & Recent Scheduler Log")
        print("  9. Back to Main Menu")

        sub = input("\nSelect an option (1-9): ").strip()

        if sub == "9" or not sub:
            break
        elif sub == "1":
            print("\n  Collection Frequency:")
            print("    a) Every N hours (default: every 2 hours)")
            print("    b) Specific times of day (e.g. 00:30, 06:00, 17:00)")
            kind = input("  Choose (a/b): ").strip().lower()
            if kind == "a":
                raw_h = input("  Run every how many hours (1-23, default 2): ").strip()
                hours = int(raw_h) if raw_h.isdigit() and 1 <= int(raw_h) <= 23 else 2
                sched["collect_mode"] = "interval"
                sched["collect_interval_hours"] = hours
                save_user_config(cfg)
                print(f"  Saved: collect every {hours} hour(s). Choose Option 3 to apply to Windows.")
            elif kind == "b":
                raw_t = input("  Enter 24h times separated by commas (e.g. 00:30, 06:00, 17:00): ").strip()
                parsed = parse_hhmm_list(raw_t)
                if not parsed:
                    print("  No valid HH:MM times entered.")
                else:
                    sched["collect_mode"] = "times"
                    sched["collect_times"] = parsed
                    save_user_config(cfg)
                    print(f"  Saved: collect at {', '.join(parsed)}. Choose Option 3 to apply to Windows.")
        elif sub == "2":
            raw_d = input("  Enter 24h digest time(s) separated by commas (e.g. 08:00, 19:00): ").strip()
            parsed = parse_hhmm_list(raw_d)
            if not parsed:
                print("  No valid HH:MM times entered.")
            else:
                sched["digest_times"] = parsed
                save_user_config(cfg)
                print(f"  Saved: digest at {', '.join(parsed)}. Choose Option 3 to apply to Windows.")
        elif sub == "3":
            try:
                apply_windows_schedules(cfg)
                print("  Windows Task Scheduler tasks registered with wake catch-up enabled.")
            except Exception as e:
                print(f"  Failed to register Windows tasks: {e}")
        elif sub == "4":
            delete_windows_task(TASK_COLLECT_NAME)
            delete_windows_task(TASK_DIGEST_NAME)
            sched["enabled"] = False
            save_user_config(cfg)
            print("  Removed scheduled tasks from Windows Task Scheduler.")
        elif sub == "5":
            run_resumable_collection(conn)
        elif sub == "6":
            run_incremental_daily_digest(conn, interactive=True)
        elif sub == "7":
            run_resumable_collection(conn)
            run_incremental_daily_digest(conn, interactive=True)
        elif sub == "8":
            for tname in (TASK_COLLECT_NAME, TASK_DIGEST_NAME):
                res = subprocess.run(
                    ["schtasks", "/Query", "/TN", tname, "/FO", "LIST"],
                    capture_output=True,
                    text=True,
                )
                print(f"\n--- {tname} ---")
                print(res.stdout.strip() if res.returncode == 0 else "  Not registered.")
            if os.path.exists(SCHEDULER_LOG_FILE):
                print("\n--- Recent Scheduler Log ---")
                with open(SCHEDULER_LOG_FILE, "r", encoding="utf-8") as lf:
                    print("".join(lf.readlines()[-15:]))

# =====================================================================
# MAIN CLI LOOP
# =====================================================================
def main():
    conn = init_db()
    while True:
        fb_session = load_firebase_session()
        fb_status = fb_session["email"] if (fb_session and fb_session.get("email")) else "Not signed in"

        print("\n" + "=" * 65)
        print(" LOCAL AI NEWS SCRAPER, CLUSTERER & DIGEST GENERATOR")
        print("=" * 65)
        print("1. Run Individual Article Mode")
        print("2. Run Full-Day Digest Mode (with Topic Clustering)")
        print("3. Manage News Sources & Treatments (Summarize / Clean / Separate)")
        print("4. Log in to a subscription site (save cookies)")
        print("5. Manage Topics, Interest Rules & Portable Backups")
        print("6. Manage Firebase Account (Sign In / Sign Out / Shared Emails)")
        print("7. Manage Automatic Schedule & Manual Runs (Windows Task Scheduler)")
        print("8. Exit")
        choice = input("\nSelect an option (1-8): ").strip()

        if choice == "8":
            break
        elif choice == "3":
            manage_sources_menu()
            continue
        elif choice == "4":
            login_url = input("Enter the website login URL: ").strip()
            if login_url:
                login_and_save_cookies(login_url)
            continue
        elif choice == "5":
            manage_interests_menu()
            continue
        elif choice == "6":
            manage_firebase_account_menu()
            continue
        elif choice == "7":
            manage_schedule_menu(conn)
            continue
        elif choice not in ("1", "2"):
            continue

        sources = load_sources()
        if not sources:
            print("\nNo sources configured yet. Please add at least one source first (Option 3).")
            continue

        cfg = load_user_config()
        language = cfg["preferences"]["language"]
        word_limits = cfg["preferences"]["word_limits"]
        rules = cfg["interest_rules"]

        print(f"\nCollecting articles from {len(sources)} source(s)...")
        articles = collect_articles_from_sources(conn, sources, headless=False)

        if not articles:
            print("\nNo new articles collected (all were duplicates or inaccessible).")
            continue

        # Apply plain-language conditional rules before processing or clustering
        kept_articles, skipped_articles = apply_interest_rules(articles, rules)
        print_filter_audit(kept_articles, skipped_articles, rules)

        if not kept_articles:
            print("All collected articles were filtered out by your interest rules.")
            continue

        if choice == "1":
            processed = run_individual_mode(kept_articles, language, word_limits)
            digest_payload = None
            mode_name = "individual"
        else:
            processed, digest_payload = run_full_day_digest_mode(kept_articles, language, word_limits)
            mode_name = "full_day_digest"

        upload_choice = input("Sync results to Firebase cloud? (Y/n): ").strip().lower()
        if upload_choice != "n":
            try:
                deliver_session_to_firebase(
                    cfg=cfg,
                    mode=mode_name,
                    language=language,
                    processed_articles=processed,
                    digest_payload=digest_payload,
                )
            except Exception as e:
                print(f"Firebase delivery failed: {e}")

        if not articles:
            print("\nNo new articles collected (all were duplicates or inaccessible).")
            continue

    conn.close()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Local AI News Aggregator & Scheduler")
    parser.add_argument("--auto-collect", action="store_true", help="Run unattended resumable article collection")
    parser.add_argument("--auto-digest", action="store_true", help="Run unattended incremental daily digest")
    parser.add_argument("--auto-all", action="store_true", help="Run collection followed by incremental digest")
    args = parser.parse_args()

    if args.auto_collect or args.auto_digest or args.auto_all:
        db_conn = init_db()
        try:
            if args.auto_collect or args.auto_all:
                run_resumable_collection(db_conn)
            if args.auto_digest or args.auto_all:
                run_incremental_daily_digest(db_conn, interactive=False)
        finally:
            db_conn.close()
    else:
        main()