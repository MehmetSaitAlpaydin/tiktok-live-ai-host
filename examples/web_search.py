"""WebSearchMixin – DuckDuckGo search helpers."""

from __future__ import annotations

import html
import re
import urllib.parse
import urllib.request

from concurrent.futures import TimeoutError

from app_constants import SEARCH_CONTEXT_WAIT_SECONDS, SEARCH_RESULT_LIMIT


class WebSearchMixin:
    """Mixin providing web search context for the LLM.

    Expects the host class to have:
        web_search_enabled, event_queue, _search_futures
    """

    def _build_search_context(self, request_id: int, prompt: str) -> list[str]:
        """Return search snippets for *prompt*, or [] if search is disabled."""
        if not self.web_search_enabled or not self._should_search(prompt):
            return []
        future = self._search_futures.pop(request_id, None)
        if future is not None:
            try:
                return future.result(timeout=SEARCH_CONTEXT_WAIT_SECONDS)
            except TimeoutError:
                future.cancel()
                self.event_queue.put(("system", "Skipping slow web search; replying first."))
                return []
            except Exception as exc:
                self.event_queue.put(("system", f"Web search error: {exc}"))
                return []
        return []

    def _should_search(self, prompt: str) -> bool:
        """Keyword heuristic: returns True when the prompt looks like a factual query."""
        lowered = prompt.lower()
        # Banter/persona questions should not wait for unrelated search results.
        return bool(re.search(
            r"\b(fiyat|haber|güncel|guncel|bugün|bugun|şimdi|son dakika|hava durumu|"
            r"latest|current|price|news)\b", lowered
        ))

    def _perform_web_search(self, prompt: str) -> list[str]:
        query = urllib.parse.quote(prompt)
        url = f"https://html.duckduckgo.com/html/?q={query}"
        req = urllib.request.Request(
            url,
            headers={"User-Agent": "Mozilla/5.0"},
            method="GET",
        )
        with urllib.request.urlopen(req, timeout=12) as response:
            page = response.read().decode("utf-8", errors="ignore")

        snippets: list[str] = []
        matches = re.findall(
            r'<a[^>]*class="result__a"[^>]*>(.*?)</a>.*?<a[^>]*class="result__snippet"[^>]*>(.*?)</a>',
            page,
            flags=re.DOTALL,
        )
        if not matches:
            matches = re.findall(
                r'class="result__title".*?<a[^>]*>(.*?)</a>.*?class="result__snippet".*?>(.*?)</a>',
                page,
                flags=re.DOTALL,
            )
        for title_html, snippet_html in matches[:SEARCH_RESULT_LIMIT]:
            title   = self._clean_html_text(title_html)
            snippet = self._clean_html_text(snippet_html)
            if title or snippet:
                snippets.append(f"- {title}: {snippet}".strip())
        return snippets

    @staticmethod
    def _clean_html_text(raw_html: str) -> str:
        text = re.sub(r"<[^>]+>", " ", raw_html)
        text = html.unescape(text)
        text = re.sub(r"\s+", " ", text).strip()
        return text
