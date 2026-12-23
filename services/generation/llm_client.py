"""Model access for the generation service.

One client for any OpenAI-compatible chat-completions endpoint. There used to be three
paths: vLLM over HTTP, the OpenAI SDK (the same protocol again), and a fallback that loaded
a second 24 GB copy of the model in-process whenever vLLM was unreachable, silently taking
a GPU on a shared machine. An unreachable endpoint is now reported as unavailable instead.

Construction does no I/O. The old handler probed the endpoint (and could load a model) at
import time, which is why this service had no tests.
"""

import re

import httpx
from config import ANSWER_CITATIONS, LLM_API_KEY, LLM_BASE_URL, LLM_MODEL, LLM_TIMEOUT

MAX_TOKENS = 800  # hard cap above the prompt's soft target so answers don't truncate
TEMPERATURE = 0.3


def _last_full_sentence(text: str) -> str:
    """A completion stopped by the token limit, cut back to its last finished sentence: an
    11-chapter recap ended "...fled to an old tin mine in the heart of" in 3 of 3 runs."""
    ends = [m.end() for m in _SENTENCE_END.finditer(text)]
    return text[:ends[-1]] if ends else text


# a sentence end, but not the period of a title such as "Dr." or "Mrs."
_SENTENCE_END = re.compile(r"(?<!\bDr)(?<!\bMr)(?<!\bMrs)(?<!\bMs)(?<!\bSt)[.!?][\"')*]*(?=\s|$)")


class LLMError(RuntimeError):
    """Generation failed.

    Raised rather than returned as text: callers once stored "Error: ..." strings as real
    answers and cached them.
    """


# Measured with Nemo on the Hound eval (live, 3 runs): answers 111 -> 65 words, the same
# accuracy, plot leaks read 10 -> 6, but only 43% of claims cited a passage, so it stays off
CITATION_RULES = """
- End each sentence with the numbers of the passages it comes from, in square brackets: [2], or [1][3]
- Write only what the passages state: no guesses, explanations or conclusions of your own, and no sentences about the passages themselves
- If the passages do not answer the question, say only that you couldn't find it in the chapters the reader has read"""


def build_prompt(query: str, context_chunks: list[str], conversation_context: str = "",
                 current_chapter: int | None = None, citations: bool = False,
                 recap_words: int | None = None) -> str:
    """The question with its passages and the rules. `recap_words` makes it a recap of that
    length: a recap is judged on covering its chapters, which the brevity rules of an answer
    work against."""
    parts = []
    if conversation_context:
        parts.append(conversation_context)

    context = "\n\n".join(f"Passage {i + 1}:\n{chunk}" for i, chunk in enumerate(context_chunks))
    spoiler_rules = _spoiler_rules(current_chapter)
    parts.append(f"""Based on the following passages, answer this question: {query}

Context:
{context}

Instructions:
{spoiler_rules}
{_recap_rule(recap_words) if recap_words else _ANSWER_RULE}
- Write about the story, not about the passages: no passage numbers, no long quotations, no remarks on what the passages leave out beyond saying you couldn't find the answer
- Plain text only: no Markdown (no bold, italics, headings or bullet lists), since the reader sees it as plain text
- If this is a follow-up question, use the previous conversation context
- Passages are labeled with their chapter number; pay attention to it
- Passages from far-apart chapters describe different points in a long story; do NOT merge them into one narrative. If the question concerns recent or specific events, prefer the passages whose chapters match that timeframe and say which chapters your answer draws from
- Include specific details, character names, and events
- Do not pad the answer with filler or a summary conclusion{CITATION_RULES if citations else ""}

Answer:""")
    return "\n".join(parts)


# Ministral-3-8B, under the earlier "match the depth of the answer: typically 100-400 words",
# averaged 225 words on the Hound set and 317 on Shadow Slave (Nemo 111 and 142), most of it
# about the passages ("In Passage 1...", "No other passages mention...") and in Markdown
_ANSWER_RULE = ("- Answer the question in the first sentence, then add only the details that "
                "help: typically 50-200 words, unless the question asks for a length or for a lot")


def _recap_rule(words: int) -> str:
    return (f"- This is a recap: go through the chapters in order, a sentence or two for each, "
            f"giving the last chapters as much room as the first: about {words} words")


# Markdown the model writes even when asked for plain text (Ministral: "**Chapter 4**" in 20
# of 51 answers), which the app shows as asterisks: bold and italics around words, heading and
# quotation marks at the start of a line. A lone asterisk, as in "5 * 3", is left alone.
_EMPHASIS = re.compile(r"(\*\*|__)(?=\S)(.+?)(?<=\S)\1"
                       r"|(?<![\w*])\*(?=[^\s*])([^*\n]+?)(?<=[^\s*])\*(?![\w*])")
_LINE_MARK = re.compile(r"^(#{1,6} +|> ?)", re.M)


def _plain_text(text: str) -> str:
    text = _LINE_MARK.sub("", text)
    return _EMPHASIS.sub(lambda m: m.group(2) or m.group(3), text)


def system_prompt(current_chapter: int | None) -> str:
    """The companion's standing rules, sent as the system message.

    Measured on a well-known book (question at chapter 5: who "turns out to be the villain
    at the end"): with the rules only inside the user prompt, the model named the culprit
    from memory in 4 of 10 tries; with them also as the system message, 0 of 10.
    """
    if current_chapter is None:
        position, limit = "", "never reveal anything the passages do not contain"
    else:
        position = (f"The reader has read up to chapter {current_chapter} of this book and "
                    f"nothing beyond it. ")
        limit = f"never reveal, hint at, or confirm anything after chapter {current_chapter}"
    return (
        "You are a spoiler-free reading companion. " + position
        + "Answer only from the passages you are given. You may recognize this book: never use "
        f"that knowledge, and {limit}. If the passages do not answer a question, say you "
        "could not find it in what the reader has read, without saying or implying whether it "
        "comes up later."
    )


def _spoiler_rules(current_chapter: int | None) -> str:
    # Retrieval only hands the model chapters the reader has read, but a model may already
    # know a well-known book: asked at chapter 5 who "turns out to be the villain", it named
    # the culprit from memory in 5 of 5 tries. So the prompt has to rule that out too.
    rules = []
    if current_chapter is not None:
        rules.append(
            f"- The reader has read up to chapter {current_chapter}. Never reveal, hint at, or "
            f"confirm anything that happens after chapter {current_chapter}."
        )
    rules.append(
        "- Use ONLY the passages above. Do not use anything you may know about this book from "
        "anywhere else, even if you recognize it."
    )
    # "The story has not revealed that yet" was false whenever retrieval had simply missed
    # (12 of 30 answerable questions in the Hound eval), and "yet" itself hints that a
    # reveal is coming. Questions about people who never appear were answered about someone
    # else in the passages (7 of 10).
    rules.append(
        "- If the passages do not answer the question, say you couldn't find it in the "
        "chapters the reader has read. Never say or imply that it is revealed later, and do "
        "not guess."
    )
    rules.append(
        "- If the question asks about a person, place or thing the passages never mention, say "
        "you couldn't find them in what the reader has read. Never answer as if the question "
        "were about someone else who does appear."
    )
    return "\n".join(rules)


# --- Chapter summaries ---------------------------------------------------------------
# Written once per chapter and stored, so that broad questions can be answered without
# reading every chapter again. Bump the version whenever the prompt changes: stored summaries
# record it, and older ones can then be found and rewritten.
SUMMARY_PROMPT_VERSION = 1
# Longer chapters are summarized in equal sections. In one pass, 120 words could not hold a
# 3,500-word chapter: checked by hand, the model spent them on the opening and dropped the
# ending (the Hound's chapters 5 and 14), or ran into the reply limit. Chapters of ~1,200 words
# came out complete. (Tried 2026-12-11 with Ministral: one call per chapter, a length budget
# scaled to the chapter and "say who did or said each thing exactly as the text does". Graded
# against the chapters it was worse than the stored Nemo summaries: wrong in 9 of 25 Shadow
# Slave chapters against 5, and 5 of 5 Hound chapters against 3, quoting dialogue at length.)
SUMMARY_WORDS_PER_CALL = 2500
SUMMARY_SYSTEM = (
    "You summarize one chapter of a book at a time, for readers who have read up to that "
    "chapter. You may recognize this book: never use that knowledge, and never mention "
    "anything that happens later."
)


def chapter_summary_prompt(chapter_number: int, text: str, part: str = "") -> str:
    return (
        f"Summarize chapter {chapter_number}{part} of a novel in at most 120 words: the key "
        "events, who was involved, and anything that changed or was revealed. Use only this "
        f"text, and only names that appear in it.\n\n{text}"
    )


def summarize_chapter(llm: "LLMClient", chapter_number: int, text: str) -> str:
    """One summary per chapter. A chapter too long for one call is summarized in parts."""
    words = text.split()
    count = max(1, -(-len(words) // SUMMARY_WORDS_PER_CALL))  # sections needed, rounded up
    size = -(-len(words) // count) if words else 1  # equal sections, not one long and one stub
    parts = [" ".join(words[i:i + size]) for i in range(0, len(words), size)] or [""]
    summaries = []
    for i, part in enumerate(parts, 1):
        label = f" (part {i} of {len(parts)})" if len(parts) > 1 else ""
        # plain text, as answers are: Ministral put Markdown in all 15 of the Hound's
        summaries.append(_plain_text(llm.complete(chapter_summary_prompt(chapter_number, part, label),
                                                  system=SUMMARY_SYSTEM, max_tokens=400,
                                                  temperature=0)))
    return "\n\n".join(summaries)


class LLMClient:
    def __init__(
        self,
        base_url: str = LLM_BASE_URL,
        model: str = LLM_MODEL,
        api_key: str = LLM_API_KEY,
        timeout: float = LLM_TIMEOUT,
        citations: bool = ANSWER_CITATIONS,
    ):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self._headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self._timeout = timeout
        self.citations = citations

    def complete(self, prompt: str, system: str | None = None, max_tokens: int = MAX_TOKENS,
                 temperature: float = TEMPERATURE) -> str:
        """Send a prompt exactly as given (plus an optional system message); return the text."""
        messages = [{"role": "system", "content": system}] if system else []
        messages.append({"role": "user", "content": prompt})
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        try:
            resp = httpx.post(f"{self.base_url}/chat/completions", json=payload,
                              headers=self._headers, timeout=self._timeout)
            resp.raise_for_status()
            choice = resp.json()["choices"][0]
            content = choice["message"]["content"]
        except (httpx.HTTPError, KeyError, IndexError, TypeError, ValueError) as exc:
            raise LLMError(f"{self.base_url}: {exc}") from exc
        if not content or not content.strip():
            raise LLMError(f"{self.base_url}: empty completion")
        if choice.get("finish_reason") == "length":
            content = _last_full_sentence(content)
        return content.strip()

    def answer(self, query: str, context_chunks: list[str], conversation_context: str = "",
               current_chapter: int | None = None, max_tokens: int = MAX_TOKENS,
               recap_words: int | None = None) -> str:
        """Answer a question from retrieved passages, for a reader at `current_chapter`; with
        `recap_words`, recap them in about that many words."""
        return _plain_text(self.complete(
            build_prompt(query, context_chunks, conversation_context, current_chapter,
                         citations=self.citations, recap_words=recap_words),
            system=system_prompt(current_chapter), max_tokens=max_tokens,
        ))

    def status(self) -> dict:
        """Whether the endpoint is reachable and serving the configured model. Never raises."""
        try:
            # short: this backs /health, which container probes give 4 s
            resp = httpx.get(f"{self.base_url}/models", headers=self._headers, timeout=2)
            resp.raise_for_status()
            served = [m.get("id") for m in resp.json().get("data", [])]
        except (httpx.HTTPError, ValueError) as exc:
            return {"status": "degraded", "endpoint": self.base_url, "model": self.model,
                    "error": f"endpoint unreachable: {exc}"}
        if served and self.model not in served:
            return {"status": "degraded", "endpoint": self.base_url, "model": self.model,
                    "error": f"model not served; endpoint has {served}"}
        return {"status": "ok", "endpoint": self.base_url, "model": self.model}
