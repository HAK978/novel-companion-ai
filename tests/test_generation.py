"""The generation service and its single LLM client, with the model endpoint stubbed.

This service had no tests before: importing it probed the model endpoint and could load a
24 GB model. Now construction does no I/O, so it can be imported and exercised directly.
"""

from pathlib import Path

import httpx
import pytest
from conftest import SERVICES, load_module
from fastapi.testclient import TestClient

MODEL = "mistralai/Ministral-3-8B-Instruct-2512"


def completion(text):
    return {"choices": [{"message": {"content": text}}]}


@pytest.fixture
def endpoint(monkeypatch):
    """Stub the model endpoint; record what was sent to it."""
    sent = []
    replies = {"post": completion("An answer."), "status": 200, "models": [MODEL]}

    def post(url, json=None, headers=None, timeout=None):
        sent.append({"url": url, "json": json, "headers": headers or {}})
        if isinstance(replies["post"], Exception):
            raise replies["post"]
        return httpx.Response(replies["status"], json=replies["post"], request=httpx.Request("POST", url))

    def get(url, headers=None, timeout=None):
        if isinstance(replies["models"], Exception):
            raise replies["models"]
        return httpx.Response(200, json={"data": [{"id": m} for m in replies["models"]]},
                              request=httpx.Request("GET", url))

    monkeypatch.setattr(httpx, "post", post)
    monkeypatch.setattr(httpx, "get", get)
    return sent, replies


@pytest.fixture
def service(endpoint):
    module = load_module("generation", "main.py", alias="generation_main")
    return TestClient(module.app)


def test_importing_the_service_does_no_io(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("network call at import time")

    monkeypatch.setattr(httpx, "post", refuse)
    monkeypatch.setattr(httpx, "get", refuse)

    load_module("generation", "main.py", alias="generation_main_import_check")


def test_answers_come_back_with_the_model_name(service, endpoint):
    endpoint[1]["post"] = completion("  Elena drew her sword.  ")

    body = service.post("/generate", json={"query": "q", "context_chunks": ["c"]}).json()

    assert body == {"answer": "Elena drew her sword.", "model_used": MODEL}


def test_the_prompt_carries_chapter_labelled_passages(service, endpoint):
    sent, _ = endpoint
    service.post("/generate", json={
        "query": "What did Elena do?",
        "context_chunks": ["[Chapter 12: The Gate]\nElena drew her sword."],
    })

    prompt = sent[0]["json"]["messages"][-1]["content"]
    assert "[Chapter 12: The Gate]" in prompt
    assert "What did Elena do?" in prompt
    assert sent[0]["json"]["model"] == MODEL


def test_an_unreachable_model_is_a_502_not_an_answer(service, endpoint):
    endpoint[1]["post"] = httpx.ConnectError("connection refused")

    response = service.post("/generate", json={"query": "q", "context_chunks": ["c"]})

    assert response.status_code == 502
    assert "answer" not in response.json()


def test_a_provider_error_is_a_502(service, endpoint):
    endpoint[1]["status"] = 500

    assert service.post("/generate", json={"query": "q", "context_chunks": []}).status_code == 502


def test_an_empty_completion_is_a_502(service, endpoint):
    endpoint[1]["post"] = completion("   ")

    assert service.post("/generate", json={"query": "q", "context_chunks": []}).status_code == 502


def test_extraction_prompt_is_sent_as_written(service, endpoint):
    # It used to go through the Q&A template, which appended "write 100-400 words and cite
    # chapters" after "return ONLY a JSON array"
    sent, replies = endpoint
    replies["post"] = completion("[]")

    service.post("/extract-entities", json={"chapter_text": "Elena drew her sword.", "chapter_number": 3})

    prompt = sent[0]["json"]["messages"][0]["content"]
    assert prompt.startswith("You are a precise entity extractor")
    assert "Based on the following passages" not in prompt
    assert "Answer the question in the first sentence" not in prompt


def test_extraction_reads_json_inside_a_code_fence(service, endpoint):
    endpoint[1]["post"] = completion('```json\n[{"name": "Elena", "aliases": []}]\n```')

    body = service.post("/extract-entities", json={"chapter_text": "t", "chapter_number": 1}).json()

    assert body["characters"] == [{"name": "Elena", "aliases": []}]


def test_api_key_is_sent_as_a_bearer_token(endpoint):
    client_module = load_module("generation", "llm_client.py", alias="generation_llm_client")
    client = client_module.LLMClient(base_url="https://api.example.com/v1", model="m", api_key="secret")

    client.complete("hi")

    assert endpoint[0][0]["headers"] == {"Authorization": "Bearer secret"}
    assert endpoint[0][0]["url"] == "https://api.example.com/v1/chat/completions"


def test_health_is_ok_when_the_model_is_served(service):
    assert service.get("/health").json()["status"] == "ok"


def test_health_reports_an_unreachable_endpoint(service, endpoint):
    # it used to report "ok" unconditionally
    endpoint[1]["models"] = httpx.ConnectError("connection refused")

    body = service.get("/health").json()

    assert body["status"] == "degraded"
    assert "unreachable" in body["error"]


def test_health_reports_a_model_the_endpoint_does_not_serve(service, endpoint):
    endpoint[1]["models"] = ["some-other-model"]

    assert service.get("/health").json()["status"] == "degraded"


def test_no_in_process_model_loading_remains():
    # The fallback loaded a second 24 GB copy onto a shared GPU when vLLM was down
    source = "\n".join(p.read_text() for p in (SERVICES / "generation").glob("*.py"))
    for marker in ("import torch", "transformers", "AutoModelForCausalLM", "cuda"):
        assert marker not in source, marker


def test_requirements_carry_no_gpu_stack():
    reqs = Path(SERVICES / "generation" / "requirements.txt").read_text().lower()
    assert "torch" not in reqs and "transformers" not in reqs


def test_prompt_forbids_outside_knowledge_and_knows_the_reading_position(service, endpoint):
    # Asked at chapter 5 who "turns out to be the villain", the model named a famous book's
    # culprit from memory; retrieval scoping cannot stop that, the prompt has to
    sent, _ = endpoint
    service.post("/generate", json={"query": "q", "context_chunks": ["c"], "current_chapter": 5})

    prompt = sent[0]["json"]["messages"][-1]["content"]
    assert "read up to chapter 5" in prompt
    assert "after chapter 5" in prompt
    assert "Use ONLY the passages" in prompt
    assert "couldn't find it in the" in prompt
    assert "Never answer as if the question" in prompt


def test_prompt_without_a_position_still_forbids_outside_knowledge(service, endpoint):
    sent, _ = endpoint
    service.post("/generate", json={"query": "q", "context_chunks": ["c"]})

    prompt = sent[0]["json"]["messages"][-1]["content"]
    assert "Use ONLY the passages" in prompt
    assert "read up to chapter" not in prompt


def test_answers_carry_the_spoiler_rules_as_a_system_message(service, endpoint):
    # with the rules only in the user prompt, a recognized book's ending leaked in 4/10
    # tries; adding them as the system message brought that to 0/10
    sent, _ = endpoint
    service.post("/generate", json={"query": "q", "context_chunks": ["c"], "current_chapter": 5})

    system, user = sent[0]["json"]["messages"]
    assert system["role"] == "system" and user["role"] == "user"
    assert "read up to chapter 5" in system["content"]
    assert "never use that knowledge" in system["content"]


def test_extraction_needs_no_reader_position(service, endpoint):
    sent, replies = endpoint
    replies["post"] = completion("[]")

    service.post("/extract-entities", json={"chapter_text": "t", "chapter_number": 3})

    assert [m["role"] for m in sent[0]["json"]["messages"]] == ["user"]


def test_health_probe_of_the_model_is_short(monkeypatch):
    # /health backs the container health check (4 s); a hanging model endpoint must not
    # make the generation container look dead
    seen = {}

    def get(url, headers=None, timeout=None):
        seen["timeout"] = timeout
        raise httpx.ConnectTimeout("timed out")

    monkeypatch.setattr(httpx, "get", get)
    client_module = load_module("generation", "llm_client.py", alias="generation_llm_client_probe")

    assert client_module.LLMClient().status()["status"] == "degraded"
    assert seen["timeout"] <= 2


# --- chapter summaries ---

CHAPTER_TEXT = ("Sunny crossed the old bridge with Nephis. The river below was dark, and "
                "neither of them looked down.")


def test_a_chapter_summary_is_written_from_the_chapter_alone(service, endpoint):
    sent, replies = endpoint
    replies["post"] = completion("Sunny and Nephis cross an old bridge.")

    body = service.post("/chapter-summary",
                        json={"chapter_number": 12, "chapter_text": CHAPTER_TEXT}).json()

    request = sent[0]["json"]
    assert body["summary"] == "Sunny and Nephis cross an old bridge."
    assert request["temperature"] == 0
    assert request["messages"][0]["role"] == "system"
    assert "never use that knowledge" in request["messages"][0]["content"]
    assert "chapter 12" in request["messages"][1]["content"]
    assert CHAPTER_TEXT in request["messages"][1]["content"]


def test_a_chapter_too_long_for_one_call_is_summarized_in_parts(service, endpoint):
    sent, replies = endpoint
    replies["post"] = completion("Part summary.")

    body = service.post("/chapter-summary",
                        json={"chapter_number": 3, "chapter_text": "word " * 6000}).json()

    # at most 2,500 words per call, in equal sections: three of 2,000, not 2,500 + 2,500 + 1,000
    assert len(sent) == 3
    assert "(part 1 of 3)" in sent[0]["json"]["messages"][1]["content"]
    assert all(m["json"]["messages"][1]["content"].split().count("word") == 2000 for m in sent)
    assert body["summary"].count("Part summary.") == 3


def test_summaries_record_the_prompt_version(service):
    body = service.get("/chapter-summary").json()

    assert body["model"] == MODEL
    assert body["prompt_version"] >= 1


def test_a_summary_fails_cleanly_when_the_model_is_unreachable(service, endpoint):
    _, replies = endpoint
    replies["post"] = httpx.ConnectError("connection refused")

    resp = service.post("/chapter-summary", json={"chapter_number": 1, "chapter_text": CHAPTER_TEXT})

    assert resp.status_code == 502


def test_an_answer_cut_off_by_the_token_limit_ends_at_its_last_sentence(service, endpoint):
    # an 11-chapter recap ended "...fled to an old tin mine in the heart of"
    reply = completion("Selden died. They met Dr. Mortimer and Dr.")
    reply["choices"][0]["finish_reason"] = "length"
    endpoint[1]["post"] = reply

    body = service.post("/generate", json={"query": "q", "context_chunks": ["c"]}).json()

    assert body["answer"] == "Selden died."


def test_a_finished_answer_is_left_whole(service, endpoint):
    endpoint[1]["post"] = completion("He waited and then")

    body = service.post("/generate", json={"query": "q", "context_chunks": ["c"]}).json()

    assert body["answer"] == "He waited and then"


def test_a_caller_can_ask_for_a_longer_answer(service, endpoint):
    sent, replies = endpoint
    replies["post"] = completion("A recap.")

    service.post("/generate", json={"query": "q", "context_chunks": ["c"], "max_tokens": 1000})

    assert sent[0]["json"]["max_tokens"] == 1000


def test_the_standard_prompt_asks_for_no_citations(service, endpoint):
    sent, _ = endpoint
    service.post("/generate", json={"query": "q", "context_chunks": ["c"], "current_chapter": 5})

    assert "square brackets" not in sent[0]["json"]["messages"][-1]["content"]
    assert service.get("/models").json()["answer_citations"] is False


def test_with_citations_on_answers_cite_their_passages(monkeypatch, endpoint):
    monkeypatch.setenv("ANSWER_CITATIONS", "1")
    service = TestClient(load_module("generation", "main.py", alias="generation_cited").app)
    sent, _ = endpoint
    service.post("/generate", json={"query": "q", "context_chunks": ["c"], "current_chapter": 5})

    prompt = sent[0]["json"]["messages"][-1]["content"]
    assert "End each sentence with the numbers of the passages" in prompt
    assert "Never reveal, hint at, or confirm" in prompt  # on top of the spoiler rules
    assert service.get("/models").json()["answer_citations"] is True


def test_answers_are_asked_for_plain_text_about_the_story(service, endpoint):
    # Ministral wrote **bold** and "In Passage 1 ..." into half its answers; the app shows
    # answers as plain text, and passage numbers mean nothing to the reader
    sent, _ = endpoint
    service.post("/generate", json={"query": "q", "context_chunks": ["c"], "current_chapter": 5})

    prompt = sent[0]["json"]["messages"][-1]["content"]
    assert "no Markdown" in prompt
    assert "no passage numbers" in prompt
    assert "unless the question asks for a length" in prompt  # recaps ask for theirs


def test_a_recap_gets_a_recaps_rules_not_an_answers(service, endpoint):
    # under the answer's "first sentence, 50-200 words", recaps dropped whole chapters' events
    sent, _ = endpoint
    service.post("/generate", json={"query": "Recap chapters 4 to 6.", "context_chunks": ["c"],
                                    "current_chapter": 6, "recap_words": 150})
    service.post("/generate", json={"query": "q", "context_chunks": ["c"], "current_chapter": 6})

    recap, answer = (s["json"]["messages"][-1]["content"] for s in sent)
    assert "about 150 words" in recap and "chapters in order" in recap
    assert "first sentence" not in recap
    assert "first sentence" in answer and "This is a recap" not in answer
    assert "no Markdown" in recap  # the shared rules still apply


@pytest.mark.parametrize("raw,shown", [
    ("In **Chapter 4**, Holmes reads *The Times*.", "In Chapter 4, Holmes reads The Times."),
    ("## Summary\n> “Grimpen,” he said.", "Summary\n“Grimpen,” he said."),
    ("It was __very__ late; 5 * 3 is 15.", "It was very late; 5 * 3 is 15."),
])
def test_markdown_the_model_writes_anyway_is_taken_out(service, endpoint, raw, shown):
    # Ministral put "**Chapter 4**" in answers despite the rule; the app shows plain text
    _, replies = endpoint
    replies["post"] = completion(raw)

    body = service.post("/generate", json={"query": "q", "context_chunks": ["c"]}).json()

    assert body["answer"] == shown


def test_chapter_summaries_are_stored_as_plain_text(service, endpoint):
    _, replies = endpoint
    replies["post"] = completion("In **Chapter 12**, Sunny crosses the *old* bridge.")

    body = service.post("/chapter-summary",
                        json={"chapter_number": 12, "chapter_text": CHAPTER_TEXT}).json()

    assert body["summary"] == "In Chapter 12, Sunny crosses the old bridge."
