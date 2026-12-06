import os
import sys
import re
import json
import sqlite3
import hashlib
import textwrap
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

JS_DELAY_MS = 3000
MIN_ARTICLE_LENGTH = 300
HOMEPAGE_SCROLL_COUNT = 3
MAX_CHUNK_CHARS = 3500              # Safe chunk size for small local LLM context windows
EMBED_CLUSTER_THRESHOLD = 0.28      # Cosine distance threshold (lower = stricter clusters)
TFIDF_CLUSTER_THRESHOLD = 0.75

VALID_TREATMENTS = ("summarize", "clean_only", "keep_separate")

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
    """Returns True if the URL explicitly contains a date that is not today."""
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
    """Removes leftover 'Read more', social prompts, and excessive blank lines."""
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
    """Scrapes ALL new articles published today from each configured source."""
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
    """Fetches dense multilingual vectors from Ollama (e.g., bge-m3)."""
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
    """Splits long text along paragraph boundaries so no content is dropped."""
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
# TWO PROCESSING MODES
# =====================================================================
def run_individual_mode(articles: list[dict], language: str, max_words: int):
    print("\n" + "=" * 65)
    print(" INDIVIDUAL ARTICLE MODE OUTPUT")
    print("=" * 65)

    for idx, art in enumerate(articles, start=1):
        print("-" * 65)
        print(f"[{idx}/{len(articles)}] [{art['source_name']} | {art['treatment'].upper()}]")
        print(f"TITLE: {art['title']}")
        print(f"URL:   {art['url']}\n")

        if art["treatment"] == "summarize":
            summary = summarize_hierarchical(art["content"], language=language, max_words=max_words)
            print("SUMMARY:")
            print(textwrap.indent(textwrap.fill(summary, width=72), "  "))
        else:
            label = "CLEANED FULL ARTICLE" if art["treatment"] == "clean_only" else "FULL ARTICLE (KEPT SEPARATE)"
            print(f"{label}:")
            print(textwrap.indent(art["content"], "  "))
        print("-" * 65 + "\n")

def run_full_day_digest_mode(articles: list[dict], language: str, max_words: int):
    to_cluster = [a for a in articles if a["treatment"] == "summarize"]
    clean_only = [a for a in articles if a["treatment"] == "clean_only"]
    keep_separate = [a for a in articles if a["treatment"] == "keep_separate"]

    today_str = datetime.now().strftime("%Y-%m-%d")
    print("\n" + "#" * 65)
    print(f" FULL-DAY NEWS DIGEST ({today_str}) | Language: {language}")
    print("#" * 65)

    # 1. Topic-Clustered Consolidated Summaries
    if to_cluster:
        clusters = run_clustering_with_evaluation(to_cluster)
        for c_idx, (_, group) in enumerate(clusters.items(), start=1):
            print("=" * 65)
            print(f" TOPIC CLUSTER {c_idx} ({len(group)} article(s))")
            print("=" * 65)

            combined_text = "\n\n".join(
                f"SOURCE: {a['source_name']}\nTITLE: {a['title']}\nCONTENT:\n{a['content']}"
                for a in group
            )
            summary = summarize_hierarchical(
                combined_text,
                language=language,
                max_words=max_words,
                is_cluster=(len(group) > 1),
            )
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

# =====================================================================
# MAIN CLI LOOP
# =====================================================================
def main():
    conn = init_db()
    while True:
        print("\n" + "=" * 65)
        print(" LOCAL AI NEWS SCRAPER, CLUSTERER & DIGEST GENERATOR")
        print("=" * 65)
        print("1. Run Individual Article Mode")
        print("2. Run Full-Day Digest Mode (with Topic Clustering)")
        print("3. Manage News Sources & Treatments (Summarize / Clean / Separate)")
        print("4. Log in to a subscription site (save cookies)")
        print("5. Exit")
        choice = input("\nSelect an option (1-5): ").strip()

        if choice == "5":
            break
        elif choice == "3":
            manage_sources_menu()
            continue
        elif choice == "4":
            login_url = input("Enter the website login URL: ").strip()
            if login_url:
                login_and_save_cookies(login_url)
            continue
        elif choice not in ("1", "2"):
            continue

        sources = load_sources()
        if not sources:
            print("\nNo sources configured yet. Please add at least one source first (Option 3).")
            continue

        vis = input("Use visible browser? (y/N - choose 'y' for NYT/strict sites): ").strip().lower()
        headless_mode = (vis != "y")

        language, max_words = get_summary_preferences()
        print(f"\nCollecting articles from {len(sources)} source(s)...")
        articles = collect_articles_from_sources(conn, sources, headless=headless_mode)

        if not articles:
            print("\nNo new articles collected (all were duplicates or inaccessible).")
            continue

        if choice == "1":
            run_individual_mode(articles, language, max_words)
        else:
            run_full_day_digest_mode(articles, language, max_words)

    conn.close()

if __name__ == "__main__":
    main()