"""Small, dependency-free policies for a responsive live conversation."""

import re
import time
from collections import OrderedDict


class ChatAdmission:
    """Accept only ! commands and bound work before inference."""

    def __init__(self):
        self.recent = OrderedDict()

    def accept(self, user_id, message, backlog, manual=False, now=None):
        now = time.monotonic() if now is None else now
        if not message.startswith(("!", "！")):
            return ""
        prompt = re.sub(r"^[!！]+\s*", "", message).strip()[:500]
        if not prompt or not any(c.isalnum() for c in prompt):
            return ""
        if manual:
            return prompt if backlog < 6 else ""
        if backlog >= 6:
            return ""
        key = user_id or "unknown"
        previous = self.recent.get(key)
        if previous:
            last_time, last_prompt = previous
            if now - last_time < 8 or (last_prompt == prompt.casefold() and now - last_time < 60):
                return ""
        self.recent[key] = (now, prompt.casefold())
        self.recent.move_to_end(key)
        while len(self.recent) > 1000:
            self.recent.popitem(last=False)
        return prompt


def spoken_reply(text, max_words=38, max_chars=240):
    """Remove model scaffolding and bound voice duration at a sentence boundary."""
    if '</think>' in (text or '').lower():
        text = re.split(r'</think>', text, flags=re.I)[-1]
    text = re.sub(r"<think>.*?</think>|<think>.*$", "", text or "", flags=re.S | re.I)
    # Some legacy thinking templates emit analysis without an opening tag.
    # Retry instead of sending that analysis to the stream's voice engine.
    if re.match(r"^(okay\b|alright\b|let me\b|let's\b|the user\b)", text.strip(), re.I):
        return ""
    text = re.sub(r"\[([^\]]+)\]\(https?://[^)]+\)", r"\1", text)
    text = re.sub(r"https?://\S+", "", text)
    text = re.sub(r"\*[^*\n]+\*", "", text)  # stage directions aren't dialogue
    text = re.sub(r"^(?:Ajdar|assistant|asistan|cevap)\s*:\s*", "", text.strip(), flags=re.I)
    text = re.sub(r"[`#*_]", "", text)
    text = re.sub(r"\s+", " ", text).strip(' "')
    sentences = re.split(r"(?<=[.!?])\s+", text)
    result = ""
    for sentence in sentences[:2]:
        candidate = (result + " " + sentence).strip()
        if len(candidate) > max_chars or len(candidate.split()) > max_words:
            break
        result = candidate
    if not result:
        result = " ".join(text.split()[:max_words])
        if len(result) > max_chars:
            result = result[:max_chars - 1].rsplit(" ", 1)[0]
        if result and result[-1] not in ".!?":
            result = result.rstrip(",;:") + "."
    return result
