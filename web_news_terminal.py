import os
import re
import sqlite3
import hashlib
import textwrap
from difflib import SequenceMatcher
from urllib.parse import urljoin, urlparse, urlunparse

from bs4 import BeautifulSoup
import trafilatura
from openai import OpenAI
from playwright.sync_api import sync_playwright, TimeoutError as PlaywrightTimeout

# =====================================================================
# CONFIGURATION
# =====================================================================
LOCAL_MODEL = "llama3.2"
AUTH_STATE_FILE = "auth_state.json"
DB_FILE = "seen_articles.db"
JS_DELAY_MS = 3000
MIN_ARTICLE_LENGTH = 300
TARGET_ARTICLES = 5  # Number of NEW articles to summarize per run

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

# Regex patterns that strongly indicate a news article URL
ARTICLE_URL_REGEX = re.compile(
    r"(/202\d/\d{2}/|"              # Date-based: /2026/11/22/... (NYT, The Star, etc.)
    r"/(news|columns|letters|story|article|world|nation|business|sport|tech)/\d+|"  # Numeric ID (MalaysiaKini)
    r"-\d{5,}|"                     # Trailing numeric ID
    r"/[a-z0-9]+-[a-z0-9]+-[a-z0-9]+-[a-z0-9]+)",  # 4+ word hyphenated slug
    re.IGNORECASE
)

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
    # Hide Playwright's webdriver flag from anti-bot scripts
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
# IMPROVED ARTICLE LINK DISCOVERY
# =====================================================================
def discover_article_links(page, base_url: str) -> list:
    print(f"Loading homepage: {base_url}...")
    try:
        page.goto(base_url, wait_until="domcontentloaded", timeout=30000)
        page.wait_for_timeout(JS_DELAY_MS)
    except PlaywrightTimeout:
        print("Warning: Homepage load timed out, attempting to parse loaded HTML anyway...")

    html = page.content()

    lower_html = html.lower()
    if any(w in lower_html for w in ("verify you are human", "enable js and disable any ad blocker", "captcha-delivery")):
        print("ERROR: Homepage blocked by anti-bot/CAPTCHA. Try Option 2 (visible browser mode).")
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
    # Return the full pool of candidates instead of slicing to 5
    return [(url, title) for _, url, title in scored_links]

# =====================================================================
# SCRAPING, VALIDATION & EXTRACTION
# =====================================================================
def fetch_and_validate_article(page, url: str) -> tuple[str | None, str | None]:
    expected_domain = urlparse(url).netloc.lower().replace("www.", "")

    try:
        response = page.goto(url, wait_until="domcontentloaded", timeout=30000)
    except PlaywrightTimeout:
        return None, "Page timed out while loading."
    except Exception as e:
        return None, f"Navigation failed: {e}"

    if not response or response.status >= 400:
        status = response.status if response else "No response"
        return None, f"HTTP Error {status}."

    try:
        page.wait_for_load_state("networkidle", timeout=8000)
    except PlaywrightTimeout:
        pass
    page.wait_for_timeout(JS_DELAY_MS)

    final_domain = urlparse(page.url).netloc.lower().replace("www.", "")
    if expected_domain not in final_domain and final_domain not in expected_domain:
        return None, f"Unexpected redirect to different domain ({final_domain})."

    html = page.content()
    extracted = trafilatura.extract(html, include_comments=False, include_tables=False)

    if not extracted or len(extracted.strip()) < MIN_ARTICLE_LENGTH:
        return None, "Extracted text is empty or too short (likely blocked or failed to render)."

    lower_text = extracted.lower()
    for indicator in BAD_CONTENT_INDICATORS:
        if indicator in lower_text and len(extracted) < 1200:
            return None, f"Paywall or block detected ('{indicator}'). Try logging in first."

    return extracted, None

# =====================================================================
# LOCAL AI SUMMARIZATION
# =====================================================================
def summarize_text(text: str) -> str:
    try:
        response = client.chat.completions.create(
            model=LOCAL_MODEL,
            messages=[
                {
                    "role": "system",
                    "content": "You are a concise news summarizer. Summarize the article in 3 to 4 plain sentences without markdown or asterisks. Only use facts from the provided text."
                },
                {"role": "user", "content": f"Summarize this:\n\n{text[:4000]}"}
            ],
            temperature=0.2
        )
        return response.choices[0].message.content
    except Exception as e:
        return f"Summarization failed: {e}"

# =====================================================================
# MAIN CLI LOOP
# =====================================================================
def main():
    conn = init_db()
    print("=" * 65)
    print(" LOCAL AI DIRECT WEB NEWS SCRAPER & SUMMARIZER")
    print("=" * 65)
    print("1. Scrape & summarize a news website (Headless)")
    print("2. Scrape & summarize with visible browser (Better for NYT / strict sites)")
    print("3. Log in to a subscription site (e.g., MalaysiaKini, NYT)")
    choice = input("\nSelect an option (1, 2, or 3): ").strip()

    if choice == "3":
        login_url = input("Enter the website login URL: ").strip()
        if login_url:
            login_and_save_cookies(login_url)
        return

    headless_mode = (choice != "2")
    site_url = input("\nEnter news website URL (e.g., https://www.malaysiakini.com/en): ").strip()
    if not site_url:
        print("No URL provided. Exiting.")
        return

    with sync_playwright() as p:
        browser, context = create_browser_context(p, headless=headless_mode)
        page = context.new_page()

        links = discover_article_links(page, site_url)
        if not links:
            print("No article links found on that page.")
            browser.close()
            return

        print(f"Found {len(links)} candidate links. Searching for {TARGET_ARTICLES} new article(s)...\n")

        summarized_count = 0

        for url, title_guess in links:
            if summarized_count >= TARGET_ARTICLES:
                break

            # Pass 1: Silently skip URL/title duplicates before loading the page
            if is_duplicate(conn, url, title=title_guess):
                continue

            article_text, error = fetch_and_validate_article(page, url)
            if error:
                continue

            page_title = title_guess or page.title() or "Untitled Article"

            # Pass 2: Silently skip content/title duplicates after extraction
            if is_duplicate(conn, url, title=page_title, content=article_text):
                continue

            summarized_count += 1
            print("-" * 65)
            print(f"[{summarized_count}/{TARGET_ARTICLES}] TITLE: {page_title}")
            print(f"      URL:   {url}")
            print("      STATUS: Summarizing locally...")

            summary = summarize_text(article_text)
            save_article_record(conn, url, page_title, article_text)

            print("\n      SUMMARY:")
            print(textwrap.indent(textwrap.fill(summary, width=70), "      "))
            print("-" * 65 + "\n")

        if summarized_count == 0:
            print("No new articles found (all discovered articles were duplicates or inaccessible).")
        elif summarized_count < TARGET_ARTICLES:
            print(f"Finished: Only {summarized_count} new article(s) were available on this page.")

        browser.close()
    conn.close()

if __name__ == "__main__":
    main()