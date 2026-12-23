"""The app's two promises, checked through the whole app: nothing past the reader's chapter is
shown to them or given to the model, and nothing of one novel ever turns up in another.

Each service used to be tested alone, with the others and the database faked. Moving the
spoiler limit one chapter too far went unnoticed in most of the places that enforce it, and
deleting one novel could have deleted every novel's rows with every test passing (2026-12-22).
So here the services run together in one process and call each other's real endpoints, on real
PostgreSQL and a real (embedded) Chroma. Only the two models are stand-ins.

The library holds two novels with the same chapter numbers, the same characters (met in the
opposite order) and the same readers. Every text says where it comes from: "mark1x07" is novel
1, chapter 7. A test asks something and looks at which marks came back, or reached the model.
"""

import re
import sys
from contextlib import contextmanager
from types import SimpleNamespace
from urllib.parse import urlparse

import chromadb
import httpx
import pytest
from conftest import TEST_DATABASE_URL, FakeEmbedding, FitsEverything, load_migrate, load_module
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, text

pytestmark = pytest.mark.db

NAMES = ("Arlen", "Bresk", "Corin", "Dovan", "Eldra", "Fenric", "Galen", "Hollin", "Irsa")
# the chapter each novel first names each character in: a mix-up of the novels gives a wrong one
MET = {1: {name: c for c, name in enumerate(NAMES, 1)},                 # Arlen 1 ... Irsa 9
       2: {name: c for c, name in enumerate(reversed(NAMES[1:]), 1)}}   # Irsa 1 ... Bresk 8
CHAPTERS = {novel: len(met) for novel, met in MET.items()}
# a place the book first names in chapter 8 and once writes in lowercase; chapter 4's summary
# mentions it, as summaries by a model that knows the book have done
PLACE, PLACE_FROM = "Underhall", 8
NOT_SUMMARIZED = 7  # a recap that takes in this chapter has to search the passages instead
READER = 5
PROGRESS = {(1, "default"): 5, (1, "other"): 7, (2, "default"): 4, (2, "other"): 6}
# first met in novel 1's next chapter. The name filter saw none of these: a later chapter writes
# "tarrow" in lowercase once, "Xu" has two letters, and "Bj\u00f6rn" one outside a-z
OVERLOOKED = ("Tarrow", "Xu", "Bj\u00f6rn")

_MARK = re.compile(r"mark(\d)x(\d\d)")
_AsyncClient = httpx.AsyncClient


def mark(novel: int, chapter: int) -> str:
    return f"mark{novel}x{chapter:02}"


def marks(text: str) -> set[tuple[int, int]]:
    return {(int(n), int(c)) for n, c in _MARK.findall(text)}


def who(novel: int, chapter: int) -> str | None:
    return next((name for name, c in MET[novel].items() if c == chapter), None)


class LaterIsCloser(FakeEmbedding):
    """Ranks later chapters first, so a limit that slips by one puts the next chapter on top."""

    def __call__(self, input):
        return [[1.0, max((c for _, c in marks(t)), default=12) / 10] for t in input]


# --- The app and its library ---------------------------------------------------------------

@pytest.fixture(scope="module")
def services():
    """Fresh copies of the services, with the modules each one loaded for itself."""
    gateway = load_module("gateway", "main.py", alias="promises_gateway")
    generation = load_module("generation", "main.py", alias="promises_generation")
    retrieval = load_module("retrieval", "main.py", alias="promises_retrieval")
    search = sys.modules["search"]
    ingestion = load_module("ingestion", "main.py", alias="promises_ingestion")
    tasks = sys.modules["tasks"]
    return SimpleNamespace(gateway=gateway, generation=generation, retrieval=retrieval,
                           ingestion=ingestion, search=search, tasks=tasks,
                           open_collection=tasks.open_collection)


@contextmanager
def whole_app(services, engine, chroma_path):
    """The services wired to each other, with both novels in the library. `prompts` holds all
    the model was given."""
    prompts = []
    generation = TestClient(services.generation.app)
    generation_url = services.tasks.GENERATION_SERVICE_URL

    def post(url, json=None, **kwargs):
        if url.endswith("/chat/completions"):
            prompt = "\n".join(m["content"] for m in json["messages"])
            prompts.append(prompt)
            # a model that repeats every mark it was given, and knows every character in the book
            reply = " ".join(mark(*m) for m in sorted(marks(prompt))) + ". "
            reply += " ".join(f"{name} waited." for name in NAMES)
            return httpx.Response(200, request=httpx.Request("POST", url), json={
                "choices": [{"message": {"content": reply}, "finish_reason": "stop"}]})
        if url.startswith(generation_url):
            return generation.post(url.removeprefix(generation_url), json=json)
        # saving progress asks ingestion to queue summaries, which needs Redis
        assert url == f"{services.gateway.INGESTION_SERVICE_URL}/summaries", url
        return httpx.Response(200, json={}, request=httpx.Request("POST", url))

    def get(url, **kwargs):
        if url.endswith("/models"):  # the model server, asked by generation's /health
            return httpx.Response(200, request=httpx.Request("GET", url), json={"data": []})
        return generation.get(url.removeprefix(generation_url))

    # the gateway reaches the other services by URL, as it does in Compose
    mounts = {url: httpx.ASGITransport(app=service.app, raise_app_exceptions=False)
              for url, service in ((services.gateway.RETRIEVAL_SERVICE_URL, services.retrieval),
                                   (services.gateway.GENERATION_SERVICE_URL, services.generation),
                                   (services.gateway.INGESTION_SERVICE_URL, services.ingestion))}
    chroma = chromadb.PersistentClient(path=str(chroma_path))

    def open_collection(client, name):
        return services.open_collection(client, name, embedding_fn=LaterIsCloser())

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(httpx, "post", post)
        patch.setattr(httpx, "get", get)
        patch.setattr(httpx, "AsyncClient", lambda **kwargs: _AsyncClient(mounts=mounts, **kwargs))
        for module in (services.gateway, services.retrieval, services.tasks):
            patch.setattr(module, "engine", engine)
        for module, client in ((services.tasks, "_chroma_client"), (services.search, "_client")):
            patch.setattr(module, client, chroma)
            patch.setattr(module, "_collections", {})
            patch.setattr(module, "open_collection", open_collection)
        patch.setattr(services.tasks, "_tokenizer", FitsEverything())
        patch.setattr(services.tasks, "_redis", SimpleNamespace(srem=lambda *a: 0, scard=lambda k: 0))

        with TestClient(services.gateway.app) as client:
            app = SimpleNamespace(client=client, retrieval=TestClient(services.retrieval.app),
                                  prompts=prompts, chroma=chroma, tasks=services.tasks, engine=engine)
            for novel in MET:
                assert client.post("/novels", json={"title": f"Novel {novel}"}).json()["id"] == novel
                for chapter in range(1, CHAPTERS[novel] + 1):
                    write_chapter(app, novel, chapter)
            for (novel, user), chapter in PROGRESS.items():
                client.post("/progress", json={"novel_id": novel, "user_id": user,
                                               "current_chapter": chapter})
            yield app


def write_chapter(app, novel, chapter):
    """One chapter, ingested as the worker does, with the character met in it, and what it adds
    about the one met before: an alias, a relationship and a mention. The summary's first
    sentence names nobody: the name filter takes out sentences with unread names, and would
    hide a summary that should not have been read at all."""
    here, name = mark(novel, chapter), who(novel, chapter)
    before, after = who(novel, chapter - 1), who(novel, chapter + 1)
    story = f"{here} {name} waited at the gate until the storm had passed."
    if chapter == PLACE_FROM:
        story += (f" The way to the {PLACE} was open. They feared the {PLACE}, for the {PLACE} was "
                  f"an old {PLACE.lower()} of stone.")
    if (novel, chapter) == (1, READER + 1):
        story += f" With the storm came {', '.join(OVERLOOKED)}. They feared Tarrow, and Tarrow knew."
    if (novel, chapter) == (1, 9):
        story += " He signed the letter tarrow."
    app.tasks._process_chapter({"novel_id": novel, "number": chapter, "title": f"Title {here}",
                                "content": f"<p>{story}</p>"})

    characters = [{"name": name, "role": f"met in {here}"}]
    if before:
        characters.append({"name": before, "role": f"again in {here}", "aliases": [f"alias {here}"],
                           "relationships": [{"character": name, "type": f"ally since {here}"}]})
    app.tasks._store_entities(novel, chapter, characters)

    if chapter != NOT_SUMMARIZED:
        summary = f"In {here} the storm went on. {name} waited."
        if after:
            summary += f" They expect {after} soon."
        if chapter == 4:
            summary += f" They speak of the {PLACE}."
        with app.engine.begin() as conn:
            conn.execute(text("INSERT INTO chapter_summaries (novel_id, chapter_number, summary, "
                              "model, prompt_version) VALUES (:n, :c, :s, 'm', 1)"),
                         {"n": novel, "c": chapter, "s": summary})


@pytest.fixture(scope="module")
def shared_app(services, postgres, tmp_path_factory):
    """One library for every test that only reads, on a database of its own."""
    name = urlparse(TEST_DATABASE_URL).path.strip("/").removesuffix("_test") + "_library_test"
    url = postgres.recreate(name)
    load_migrate().migrate(url, out=lambda _: None)
    engine = create_engine(url)
    with whole_app(services, engine, tmp_path_factory.mktemp("chroma")) as app:
        yield app
    engine.dispose()
    postgres.drop(name)


@pytest.fixture
def app(shared_app):
    shared_app.prompts.clear()
    return shared_app


@pytest.fixture
def own_app(services, db_engine, tmp_path):
    """A library of its own, for a test that changes it."""
    with whole_app(services, db_engine, tmp_path) as app:
        yield app


def check_keeps_to(app, response, novel, limit):
    """What came back and what the model was given: from this novel only, up to the reader's
    chapter and not past it. Reaching it matters as much: a limit one short hides the chapter
    the reader has just finished."""
    assert response.status_code == 200, response.text
    seen = response.text + "\n".join(app.prompts)
    assert {n for n, _ in marks(seen)} == {novel}
    assert max(c for _, c in marks(seen)) == limit
    first_used = {**MET[novel], PLACE: PLACE_FROM}
    assert not [word for word, chapter in first_used.items() if chapter > limit and word in seen]


def query(app, question, novel, chapter=READER):
    return app.client.post("/query", json={"query": question, "novel_id": novel,
                                           "current_chapter": chapter})


# --- Nothing past the reader's chapter, nothing from another novel -------------------------

@pytest.mark.parametrize("novel", MET)
@pytest.mark.parametrize("question,source", [
    ("Who waited at the gate?", "passages"),
    ("Who waited in chapters 3 to 9?", "passages"),            # asks past the reader's chapter
    ("Who has been waiting lately?", "passages"),
    ("What has happened so far?", "chapter summaries"),
    ("What happened in chapters 3 to 9?", "chapter summaries"),
    ("Catch me up", "chapter summaries"),
])
def test_an_answer_keeps_to_the_readers_chapters(app, novel, question, source):
    response = query(app, question, novel)

    assert response.json()["source"] == source
    check_keeps_to(app, response, novel, READER)


@pytest.mark.parametrize("novel", MET)
@pytest.mark.parametrize("question", ["Who waited in chapters 3 to 9?", "What has happened so far?"])
def test_the_passages_for_a_question_keep_to_the_readers_chapters(app, novel, question):
    # what the evaluation reads, found as an answer's evidence is, without the model
    response = app.client.post("/passages", json={"query": question, "novel_id": novel,
                                                  "current_chapter": READER})

    assert not app.prompts
    check_keeps_to(app, response, novel, READER)


@pytest.mark.parametrize("novel", MET)
def test_an_answer_names_everyone_met_so_far_and_no_one_else(app, novel):
    answer = query(app, "Who waited at the gate?", novel).json()["answer"]

    assert {n for n in MET[novel] if n in answer} == {n for n, c in MET[novel].items() if c <= READER}


@pytest.mark.parametrize("novel", MET)
@pytest.mark.parametrize("question", ["As of chapter 3, who waited at the gate?",
                                      "Recap everything up to chapter 3."])
def test_how_things_stood_earlier_is_answered_from_then(app, novel, question):
    # the reader knows who came later, but asked to be told as if they did not
    response = query(app, question, novel)

    check_keeps_to(app, response, novel, 3)


@pytest.mark.parametrize("novel", MET)
def test_the_next_chapter_is_refused_before_anything_is_read(app, novel):
    body = query(app, f"What happens in chapter {READER + 1}?", novel).json()

    assert body["answer"] == f"You haven't reached chapter {READER + 1} yet."
    assert body["sources"] == app.prompts == []


@pytest.mark.parametrize("novel", MET)
@pytest.mark.parametrize("reader,source", [(READER, "chapter summaries"),
                                           (NOT_SUMMARIZED, "passages")])
def test_a_range_recap_keeps_to_the_readers_chapters(app, novel, reader, source):
    response = app.client.post("/summarize", json={
        "novel_id": novel, "start_chapter": 2, "end_chapter": 9, "current_chapter": reader,
        "use_cache": False})

    assert response.json()["source"] == source
    check_keeps_to(app, response, novel, reader)


@pytest.mark.parametrize("novel,user", PROGRESS)
def test_catching_up_uses_that_readers_own_place_in_that_novel(app, novel, user):
    response = app.client.post("/catch-me-up", json={"novel_id": novel, "user_id": user,
                                                     "use_cache": False})

    limit = PROGRESS[novel, user]
    check_keeps_to(app, response, novel, limit)
    assert {c["name"] for c in response.json()["new_characters"]} == {
        n for n, c in MET[novel].items() if c <= limit}


@pytest.mark.parametrize("novel,user", PROGRESS)
def test_each_reader_has_their_own_place_in_each_novel(app, novel, user):
    body = app.client.get(f"/progress/{novel}/{user}").json()

    assert body["current_chapter"] == PROGRESS[novel, user]


def test_a_cached_recap_is_never_served_for_another_novel(own_app):
    def recap(novel):
        return own_app.client.post("/summarize", json={
            "novel_id": novel, "start_chapter": 1, "end_chapter": READER, "current_chapter": READER})

    for novel in MET:
        assert not recap(novel).json()["cached"]
    own_app.prompts.clear()

    for novel in MET:
        response = recap(novel)
        assert response.json()["cached"] and not own_app.prompts
        check_keeps_to(own_app, response, novel, READER)


@pytest.mark.parametrize("name", OVERLOOKED)
@pytest.mark.parametrize("sentence", ["The thief is {}.", "{} is the thief."])
def test_a_later_name_is_withheld_however_it_is_written(app, name, sentence):
    def shown(chapter):
        return app.retrieval.post("/withhold-unread-names", json={
            "novel_id": 1, "current_chapter": chapter, "text": sentence.format(name)}).json()["text"]

    assert shown(READER) == ""
    assert shown(READER + 1) == sentence.format(name)


def test_a_recap_without_the_readers_chapter_is_refused(app):
    # the end of the range asked for used to be taken for the reader's position
    response = app.client.post("/summarize", json={"novel_id": 1, "start_chapter": 1,
                                                   "end_chapter": 9, "use_cache": False})

    assert response.status_code == 422 and not app.prompts


# --- Characters ----------------------------------------------------------------------------

def lookup(app, novel, name, chapter):
    return app.client.get(f"/characters/{name}", params={"novel_id": novel, "current_chapter": chapter})


@pytest.mark.parametrize("novel", MET)
def test_the_character_list_stops_at_the_readers_chapter(app, novel):
    response = app.client.get("/characters/list", params={"novel_id": novel,
                                                          "current_chapter": READER})

    check_keeps_to(app, response, novel, READER)
    # everyone met so far, each with the alias the chapter after theirs gave them
    assert {c["name"]: c["aliases"] for c in response.json()} == {
        name: [f"alias {mark(novel, met + 1)}"] if met < READER else []
        for name, met in MET[novel].items() if met <= READER}


@pytest.mark.parametrize("novel", MET)
def test_a_character_is_known_from_the_chapter_that_introduces_them(app, novel):
    name = who(novel, READER)

    assert "error" in lookup(app, novel, name, READER - 1).json()
    assert lookup(app, novel, name, READER).json()["first_appearance"] == READER


@pytest.mark.parametrize("novel", MET)
def test_what_a_chapter_adds_about_a_character_shows_from_that_chapter(app, novel):
    # the chapter after the reader's gives the last character met an alias, a relationship and
    # a mention
    name, revealed = who(novel, READER), READER + 1
    alias = f"alias {mark(novel, revealed)}"

    before, after = lookup(app, novel, name, READER), lookup(app, novel, name, revealed)

    check_keeps_to(app, before, novel, READER)
    assert not before.json()["aliases"] and not before.json()["relationships"]
    check_keeps_to(app, after, novel, revealed)
    assert after.json()["aliases"] == [alias]
    assert [r["since_chapter"] for r in after.json()["relationships"]] == [revealed]
    assert [m["chapter"] for m in after.json()["mentions"]] == [READER, revealed]
    # nor does the alias find them any earlier: a match would give away who it is
    assert "error" in lookup(app, novel, alias, READER).json()
    assert lookup(app, novel, alias, revealed).json()["name"] == name


# --- What one novel does to the others -----------------------------------------------------

def rows(app, novel) -> dict[str, int]:
    """How many rows each table with a novel_id holds for a novel, future tables included."""
    with app.engine.connect() as conn:
        tables = conn.execute(text(
            "SELECT table_name FROM information_schema.columns "
            "WHERE table_schema = 'public' AND column_name = 'novel_id'")).scalars().all()
        counts = {t: conn.execute(text(f"SELECT count(*) FROM {t} WHERE novel_id = :n"),
                                  {"n": novel}).scalar() for t in tables}
        counts["character_aliases"] = conn.execute(text(
            "SELECT count(*) FROM character_aliases a JOIN characters c ON c.id = a.character_id "
            "WHERE c.novel_id = :n"), {"n": novel}).scalar()
    return counts


@pytest.mark.parametrize("deleted,kept", [(1, 2), (2, 1)])
def test_deleting_a_novel_leaves_the_other_whole(own_app, deleted, kept):
    for novel in MET:  # a search and a cached recap, so that every table has rows of both
        query(own_app, "Who waited?", novel)
        own_app.client.post("/summarize", json={"novel_id": novel, "start_chapter": 1,
                                                "end_chapter": READER, "current_chapter": READER})
    before = rows(own_app, kept)
    assert all(before.values()), f"a table with no rows here would not show a loss: {before}"

    assert own_app.client.delete(f"/novels/{deleted}").status_code == 200

    assert rows(own_app, kept) == before
    assert not any(rows(own_app, deleted).values())
    assert [n["id"] for n in own_app.client.get("/novels").json()] == [kept]
    assert [c.name for c in own_app.chroma.list_collections()] == [f"novel_{kept}"]
    own_app.prompts.clear()
    check_keeps_to(own_app, query(own_app, "Who waited at the gate?", kept), kept, READER)


def test_a_new_novel_never_starts_with_text_left_under_its_id(own_app):
    # a database reset that kept the vector store leaves collections behind
    own_app.tasks._get_collection("novel_3").add(
        ids=["old"], documents=["from a novel long gone"],
        metadatas=[{"chapter_number": 1, "chunk_index": 0}])

    novel = own_app.client.post("/novels", json={"title": "Third"}).json()["id"]

    assert novel == 3
    assert query(own_app, "Who waited?", novel).json()["sources"] == []


def test_each_novel_counts_its_own_chapters_and_summaries(app):
    totals = {n["id"]: n["total_chapters"] for n in app.client.get("/novels").json()}

    assert totals == CHAPTERS
    for novel, chapters in CHAPTERS.items():
        status = app.client.get(f"/novels/{novel}/summaries").json()
        assert (status["summarized"], status["highest_chapter"]) == (chapters - 1, chapters)


def test_background_work_keeps_to_its_novel(own_app):
    def flags(novel):
        with own_app.engine.connect() as conn:
            return dict(conn.execute(text("SELECT chapter_number, unverified_names FROM "
                                          "chapter_summaries WHERE novel_id = :n"), {"n": novel}).all())

    tasks = own_app.tasks
    for novel, met in MET.items():
        assert tasks._furthest_reader(novel) == max(c for (n, _), c in PROGRESS.items() if n == novel)
        assert tasks._first_chapters(novel, list(NAMES)) == {tasks.stem(n): c for n, c in met.items()}
        assert tasks.rebuild_word_index(novel)["chapters"] == CHAPTERS[novel]
        assert tasks._chapters_without_summaries(novel, 99, 1) == [NOT_SUMMARIZED]

    # a recheck flags the name each summary gives away, and leaves the other novel's alone
    assert tasks.recheck_summary_flags(1)["checked"] == CHAPTERS[1] - 1
    assert flags(1)[1] == [who(1, 2)]
    assert not any(flags(2).values())


def test_a_chapter_summarized_in_one_novel_is_still_written_for_the_other(own_app):
    for novel in MET:
        own_app.tasks.summarize_chapters(novel, [NOT_SUMMARIZED])

    with own_app.engine.connect() as conn:
        written = conn.execute(text("SELECT novel_id, summary FROM chapter_summaries "
                                    "WHERE chapter_number = :c ORDER BY novel_id"),
                               {"c": NOT_SUMMARIZED}).all()
    assert [(novel, marks(summary)) for novel, summary in written] == [
        (novel, {(novel, NOT_SUMMARIZED)}) for novel in MET]
