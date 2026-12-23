"""Measure search on its own: does the app find the passages a question needs? No model needed.

    python eval/run_search.py --set eval/sets/hound.search.jsonl --novel-id 4
    python eval/run_search.py --set eval/sets/shadow-slave.search.jsonl --novel-id 3 \
        --compare eval/results/search-shadow-slave-20261223-101500.json

Each question goes to the gateway's /passages, which looks for evidence exactly as /query does,
at each reading position in `asked_at`: the chapter that holds the answer, which is the easiest
place to ask from, and where the reader really is ("later"). A question has one part or several,
each with quotes from the book of which any one is enough; a part is found when a passage holds
at least half of one of its quotes (a quote can straddle two passages). Only these quotes count,
so a figure is a lower bound: another passage may answer as well.

Read the families apart, since they answer different questions:
  generated  written by a model with the passage in front of it, so it repeats the passage's words
  reworded   the same questions as a reader who half remembers would put them, written from the
             question and its answer alone
  real       asked by the reader while reading; most need several passages
Adding keyword search looked like a gain of 17 points on Shadow Slave's generated questions, and
lost on the reworded ones (2026-12-22): a change should win on reworded and real questions.

--compare counts, for each family, the questions a change gained and lost against an earlier
run, with McNemar's exact p. Results go to eval/results/search-<set>-<timestamp>.json, by
question id and without book text.
"""

import argparse
import json
import re
import statistics
import subprocess
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from math import comb
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]


def letters(text: str) -> str:
    """Letters and digits alone: quotes, dashes and spacing differ between copies of a book."""
    return re.sub(r"[^A-Za-z0-9]", "", text).lower()


def holds(passage: str, quote: str) -> bool:
    """Whether a passage (as from letters()) has either half of a quote."""
    quote = letters(quote)
    middle = (len(quote) + 1) // 2
    return quote[:middle] in passage or quote[-middle:] in passage


def parts_found(item: dict, passages: list[dict]) -> list[bool]:
    texts = [letters(p["text"]) for p in passages]
    return [any(holds(t, q) for t in texts for q in part["quotes"]) for part in item["parts"]]


def ask(gateway: str, novel_id: int, item: dict, chapter: int) -> dict:
    started = time.perf_counter()
    resp = httpx.post(f"{gateway}/passages", timeout=120, json={
        "query": item["question"], "novel_id": novel_id, "current_chapter": chapter})
    resp.raise_for_status()
    body = resp.json()
    return {"id": item["id"], "family": item["family"], "chapter": chapter,
            "asked": ("once" if len(item["asked_at"]) == 1 else
                      "at its chapter" if chapter == item["asked_at"][0] else "later"),
            "found": parts_found(item, body["passages"]), "source": body["source"],
            "scope": body["scope"], "passages": len(body["passages"]),
            "seconds": round(time.perf_counter() - started, 3)}


def run(gateway: str, novel_id: int, items: list[dict], parallel: int = 8) -> list[dict]:
    asked = [(item, chapter) for item in items for chapter in item["asked_at"]]
    with ThreadPoolExecutor(parallel) as pool:
        return list(pool.map(lambda pair: ask(gateway, novel_id, *pair), asked))


def groups(rows: list[dict]) -> dict[tuple[str, str], list[dict]]:
    out = defaultdict(list)
    for row in rows:
        out[row["family"], row["asked"]].append(row)
    return dict(out)


def summarize(rows: list[dict]) -> list[dict]:
    return [{"family": family, "asked": asked, "questions": len(rs),
             # every part the question needs, and the average share of its parts
             "complete": sum(all(r["found"]) for r in rs),
             "parts_found": round(statistics.mean(sum(r["found"]) / len(r["found"]) for r in rs), 3),
             "passages": round(statistics.mean(r["passages"] for r in rs), 1)}
            for (family, asked), rs in groups(rows).items()]


def compare(rows: list[dict], before: list[dict]) -> list[dict]:
    """Questions whose share of parts found rose or fell, and how likely that split is by chance."""
    old = {(r["id"], r["chapter"]): sum(r["found"]) for r in before}
    out = []
    for (family, asked), rs in groups(rows).items():
        changes = [sum(r["found"]) - old[r["id"], r["chapter"]] for r in rs
                   if (r["id"], r["chapter"]) in old]
        gained, lost = sum(c > 0 for c in changes), sum(c < 0 for c in changes)
        n = gained + lost
        p = min(1.0, 2 * sum(comb(n, k) for k in range(min(gained, lost) + 1)) / 2 ** n) if n else 1.0
        out.append({"family": family, "asked": asked, "compared": len(changes), "gained": gained,
                    "lost": lost, "p": round(p, 4)})
    return out


def table(rows: list[dict]) -> str:
    head = list(rows[0])
    cells = [head] + [[str(r[h]) for h in head] for r in rows]
    widths = [max(len(c[i]) for c in cells) for i in range(len(head))]
    return "\n".join("  ".join(v.ljust(w) for v, w in zip(c, widths, strict=True)) for c in cells)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", required=True)
    ap.add_argument("--novel-id", type=int, required=True)
    ap.add_argument("--gateway", default="http://localhost:8000")
    ap.add_argument("--compare", help="an earlier result to count gains and losses against")
    ap.add_argument("--note", default="", help="what is being tried, kept with the result")
    args = ap.parse_args()

    path = Path(args.set)
    items = [json.loads(line) for line in path.open() if line.strip()]
    started = time.perf_counter()
    rows = run(args.gateway, args.novel_id, items)
    result = {"set": args.set, "note": args.note, "date": datetime.now().isoformat(timespec="seconds"),
              "revision": subprocess.run(["git", "describe", "--always", "--dirty"], cwd=ROOT,
                                         capture_output=True, text=True).stdout.strip(),
              "summary": summarize(rows)}
    print(table(result["summary"]))
    print(f"{len(rows)} searches in {time.perf_counter() - started:.0f} s, "
          f"median {statistics.median(r['seconds'] for r in rows):.2f} s with 8 at a time")
    if args.compare:
        before = json.loads(Path(args.compare).read_text())
        result["compared_with"], result["changes"] = args.compare, compare(rows, before["results"])
        print(f"\nagainst {args.compare} {before.get('note', '')}\n{table(result['changes'])}")
    out = ROOT / "eval" / "results" / (f"search-{path.name.split('.')[0]}-"
                                       f"{datetime.now().strftime('%Y%m%d-%H%M%S')}.json")
    out.write_text(json.dumps({**result, "results": rows}, indent=1))
    print(f"\nwrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
