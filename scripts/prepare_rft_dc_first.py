"""Build Deep-Cut-first list-RFT data (`rft_dc_first`) from a model's own sampled pool.

Per dev-train prompt, the model's distinct strict-valid answers become list examples whose first answer is one of
its own Deep Cut+ answers (gems first, then the Deep Cuts it produced most often, near-ties broken at random), followed
by up to 4 other valid answers by score. Prompts without a Deep Cut+ answer get one list led by their best valid
answer, so validity stays supervised. Jul-Aug prompts get at most one list.

With --wiki, off-sheet answers on small sheets (< --wiki-max-sheet answers) that are an exact Wikipedia article
title (case-insensitive, after redirects, not a disambiguation page) count as Deep Cut candidates. This checks that
the thing exists, not that it fits the prompt.

Input is a pool from scripts/sample_pool.py. Output: train.jsonl and valid.jsonl (a seeded hold-out of --monitor
prompts) in the chat format of scripts/prepare_list_rft.py.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from krillion.data import ROOT
from krillion.match import normalize
from krillion.prompts import list_messages

USER_AGENT = "KrillionResearch/0.1"  # never the default UA in krillion/tools.py (it carries a personal handle)
GEM, DEEP_CUT = 100, 85
MAX_LIST = 5
WIKI_BATCH = 50
_BAD_TITLE_CHARS = set("#<>[]|{}")


@dataclass
class Candidate:
    key: str  # normalized sheet answer (or normalized text for wiki answers)
    score: int
    tier: str
    source: str  # "sheet" or "wiki"
    surfaces: Counter = field(default_factory=Counter)
    completions: set = field(default_factory=set)

    @property
    def text(self) -> str:
        return self.surfaces.most_common(1)[0][0]  # Counter keeps first-seen order on ties

    @property
    def count(self) -> int:
        return len(self.completions)


# ---------------------------------------------------------------- pool

def read_pool(path: Path) -> list[dict]:
    """Read pool rows, skipping a partly written last line and duplicate keys (the pool may still be growing)."""
    rows, seen = [], set()
    with path.open() as f:
        lines = f.readlines()
    for i, line in enumerate(lines):
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            if i == len(lines) - 1:
                print(f"skipping partial last line of {path}", file=sys.stderr)
                continue
            raise
        if row["key"] not in seen:
            seen.add(row["key"])
            rows.append(row)
    return rows


def off_sheet_texts(row: dict) -> list[str]:
    """Answers with no strict and no semi_strict match, in first-seen order, one per normalized form."""
    out = {}
    for comp in row["completions"]:
        for a in comp["answers"]:
            if a["strict"] is None and a["semi_strict"] is None and normalize(a["text"]):
                out.setdefault(normalize(a["text"]), a["text"])
    return list(out.values())


def candidates(row: dict, wiki_ok: set[str] | None = None) -> dict[str, Candidate]:
    """Distinct valid answers of one prompt. wiki_ok: normalized off-sheet texts accepted as Deep Cuts."""
    out: dict[str, Candidate] = {}
    for i, comp in enumerate(row["completions"]):
        for a in comp["answers"]:
            hit = a["strict"]
            if hit is not None:
                key = normalize(hit["answer"])
                cand = out.setdefault(key, Candidate(key, hit["score"], hit["tier"], "sheet"))
            elif wiki_ok and a["semi_strict"] is None and normalize(a["text"]) in wiki_ok:
                key = normalize(a["text"])
                cand = out.setdefault(key, Candidate(key, DEEP_CUT, "deepcut", "wiki"))
            else:
                continue
            cand.surfaces[a["text"].strip()] += 1
            cand.completions.add(i)
    return out


# ---------------------------------------------------------------- lists

def _pick(pool: list[Candidate], rng: random.Random, tie_margin: int, prefer: str = "common",
          rare_max: int = 3) -> Candidate:
    """Highest score, sheet-verified before wiki, then most produced; counts within tie_margin of the top are ties.

    prefer="rare": within the top tier, pick at random among answers the model produced at most rare_max times
    (known but rarely chosen); if none, the least produced.
    """
    best = max((c.score, c.source == "sheet") for c in pool)
    tier = [c for c in pool if (c.score, c.source == "sheet") == best]
    if prefer == "rare":
        rare = [c for c in tier if c.count <= rare_max] or [min(tier, key=lambda c: (c.count, c.key))]
        return rng.choice(sorted(rare, key=lambda c: c.key))
    top = max(c.count for c in tier)
    return rng.choice(sorted((c for c in tier if c.count >= top - tie_margin), key=lambda c: c.key))


def first_answers(cands: dict[str, Candidate], n: int, rng: random.Random, tie_margin: int,
                  include_no_dc: bool, prefer: str = "common", rare_max: int = 3) -> list[Candidate]:
    pool = [c for c in cands.values() if c.score >= DEEP_CUT]
    if not pool:
        if not include_no_dc or not cands:
            return []
        pool, n = list(cands.values()), 1
    picked = []
    while pool and len(picked) < n:
        choice = _pick(pool, rng, tie_margin, prefer if pool[0].score >= DEEP_CUT else "common", rare_max)
        picked.append(choice)
        pool.remove(choice)
    return picked


def build_lists(cands: dict[str, Candidate], max_lists: int, rng: random.Random, tie_margin: int = 1,
                include_no_dc: bool = True, prefer: str = "common", rare_max: int = 3) -> list[list[Candidate]]:
    if len(cands) < 2:
        return []
    lists = []
    for first in first_answers(cands, max_lists, rng, tie_margin, include_no_dc, prefer, rare_max):
        rest = [c for c in cands.values() if c is not first]
        rng.shuffle(rest)  # equal-score ties at random, so a prompt's lists vary
        rest.sort(key=lambda c: (-c.score, c.source != "sheet"))
        lists.append([first, *rest[:MAX_LIST - 1]])
    return lists


def to_row(prompt: str, answers: list[Candidate]) -> dict:
    chat = list_messages(prompt, MAX_LIST)
    lines = ["<answer>", *(f"- {c.text}" for c in answers), "</answer>"]
    chat.append({"role": "assistant", "content": "\n".join(lines)})
    return {"messages": chat}


def first_kind(c: Candidate) -> str:
    if c.score >= GEM:
        return "gem"
    if c.score >= DEEP_CUT:
        return "deepcut_wiki" if c.source == "wiki" else "deepcut"
    return "other"


# ---------------------------------------------------------------- wikipedia

def title_variants(text: str) -> list[str]:
    """As written, then sentence case and title case (MediaWiki only folds the first letter)."""
    text = " ".join(text.split())
    if not text or len(text) > 250 or _BAD_TITLE_CHARS & set(text):
        return []
    variants = [text, text[:1].upper() + text[1:].lower(), " ".join(w[:1].upper() + w[1:].lower()
                                                                      for w in text.split())]
    return list(dict.fromkeys(variants))


def resolve_batch(data: dict, titles: list[str]) -> dict[str, str]:
    """Map each requested title to 'article', 'disambiguation' or 'missing' from one action=query response."""
    q = data.get("query", {})
    hops = {n["from"]: n["to"] for n in q.get("normalized", [])}
    redirects = {r["from"]: r["to"] for r in q.get("redirects", [])}
    pages = {}
    for page in q.get("pages", []):
        if page.get("missing") or page.get("invalid") or "title" not in page:
            continue
        disambig = "disambiguation" in (page.get("pageprops") or {})
        pages[page["title"]] = "disambiguation" if disambig else "article"
    out = {}
    for title in titles:
        t = hops.get(title, title)
        for _ in range(5):  # redirect chains are resolved server-side, but be safe
            if t not in redirects:
                break
            t = redirects[t]
        out[title] = pages.get(t, "missing")
    return out


class WikiTitles:
    """Batched, cached exact-title lookups through krillion.tools.WikiToolBox's SQLite cache.

    The network fetcher sends only USER_AGENT, waits min_interval seconds between requests and backs off on 429/503.
    Pass fetcher= in tests to avoid the network.
    """

    def __init__(self, cache_path: Path, fetcher=None, min_interval: float = 1.0, max_retries: int = 6):
        import krillion.tools as tools

        tools.USER_AGENT = USER_AGENT  # belt and braces: our fetcher never uses the module UA anyway
        self.min_interval, self.max_retries = min_interval, max_retries
        self._last = 0.0
        self.requests = 0
        self.box = tools.WikiToolBox(cache_path, fetcher=fetcher or self._fetch)

    def _fetch(self, url: str) -> dict:
        for attempt in range(self.max_retries):
            wait = self.min_interval - (time.monotonic() - self._last)
            if wait > 0:
                time.sleep(wait)
            self._last = time.monotonic()
            self.requests += 1
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/json"})
            try:
                with urllib.request.urlopen(req, timeout=30) as resp:
                    return json.loads(resp.read().decode("utf-8"))
            except urllib.error.HTTPError as exc:
                if exc.code in (429, 503) and attempt + 1 < self.max_retries:
                    retry = exc.headers.get("Retry-After")
                    delay = float(retry) if retry and retry.isdigit() else 5.0 * 2 ** attempt
                    print(f"wiki {exc.code}, sleeping {min(delay, 120):.0f}s", file=sys.stderr)
                    time.sleep(min(delay, 120.0))
                    continue
                raise
            except urllib.error.URLError:
                if attempt + 1 < self.max_retries:
                    time.sleep(5.0 * 2 ** attempt)
                    continue
                raise
        raise RuntimeError("unreachable")

    def statuses(self, titles: list[str]) -> dict[str, str]:
        titles = list(dict.fromkeys(titles))
        out = {}
        for i in range(0, len(titles), WIKI_BATCH):
            batch = titles[i:i + WIKI_BATCH]
            data = self.box._api({"action": "query", "titles": "|".join(batch), "redirects": "1",
                                  "prop": "pageprops", "ppprop": "disambiguation"})
            out.update(resolve_batch(data, batch))
        return out

    def check(self, texts: list[str]) -> dict[str, str]:
        """Status per text: 'article' if any case variant is an article, else 'disambiguation' or 'missing'."""
        variants = {t: title_variants(t) for t in dict.fromkeys(texts)}
        status = self.statuses([v[0] for v in variants.values() if v])
        retry = [x for t, v in variants.items() if v and status[v[0]] != "article" for x in v[1:]]
        status.update(self.statuses([x for x in retry if x not in status]))
        out = {}
        for t, v in variants.items():
            found = [status[x] for x in v if x in status]
            out[t] = ("article" if "article" in found else "disambiguation" if "disambiguation" in found
                      else "missing")
        return out


def wiki_accept(rows: list[dict], check, max_sheet: int) -> tuple[dict[str, set[str]], dict]:
    """Per prompt key, the normalized off-sheet answers that are Wikipedia articles. check: texts -> statuses."""
    eligible = {r["key"]: off_sheet_texts(r) for r in rows if r["sheet_size"] < max_sheet}
    status = check([t for texts in eligible.values() for t in texts]) if eligible else {}
    accepted = {key: {normalize(t) for t in texts if status.get(t) == "article"} for key, texts in eligible.items()}
    counts = Counter(status.get(t, "skipped") for texts in eligible.values() for t in texts)
    stats = {"prompts_checked": len(eligible), "off_sheet_checked": sum(map(len, eligible.values())),
             "distinct_texts": len(status), **{f"off_sheet_{k}": v for k, v in sorted(counts.items())}}
    return accepted, stats


# ---------------------------------------------------------------- control comparison

def control_firsts(paths: list[Path]) -> dict[str, set[str]]:
    out = defaultdict(set)
    for path in paths:
        if not path.exists():
            continue
        for line in path.open():
            msgs = json.loads(line)["messages"]
            lines = [x for x in msgs[-1]["content"].splitlines() if x.startswith("- ")]
            if lines:
                out[msgs[1]["content"]].add(normalize(lines[0][2:]))
    return out


# ---------------------------------------------------------------- main

def build(rows: list[dict], args, wiki: dict[str, set[str]] | None = None):
    """Return (train rows, valid rows, stats) without touching disk."""
    per_prompt = []
    for row in rows:
        rng = random.Random(f"{args.seed}:{row['key']}")
        cands = candidates(row, (wiki or {}).get(row["key"]))
        cap = args.max_lists_per_prompt
        if row["key"][5:7] in ("07", "08"):
            cap = min(cap, args.early_months_max)
        lists = build_lists(cands, cap, rng, args.tie_margin, args.include_no_dc, getattr(args, "prefer", "common"),
                            getattr(args, "rare_max", 3)) if cap > 0 else []
        per_prompt.append((row, lists))

    with_lists = [p for p in per_prompt if p[1]]
    order = sorted(with_lists, key=lambda p: p[0]["key"])
    random.Random(args.seed).shuffle(order)
    monitor, train = order[:args.monitor], order[args.monitor:]
    train_rows = [(row, lst) for row, lists in train for lst in lists]
    valid_rows = [(row, lst) for row, lists in monitor for lst in lists]
    random.Random(args.seed + 1).shuffle(train_rows)

    all_lists = [(row, lst) for row, lists in with_lists for lst in lists]
    stats = {
        "pool_prompts": len(rows),
        "prompts_with_lists": len(with_lists),
        "prompts_without_lists": len(rows) - len(with_lists),
        "prompts_led_by_dc_plus": sum(lists[0][0].score >= DEEP_CUT for _, lists in with_lists),
        "train_prompts": len(train), "monitor_prompts": len(monitor),
        "train_lists": len(train_rows), "monitor_lists": len(valid_rows),
        "first_answer": dict(Counter(first_kind(lst[0]) for _, lst in all_lists)),
        "lists_per_month": dict(sorted(Counter(row["key"][:7] for row, _ in all_lists).items())),
        "lists_per_prompt": dict(sorted(Counter(len(lists) for _, lists in with_lists).items())),
        "list_lengths": dict(sorted(Counter(len(lst) for _, lst in all_lists).items())),
        "answers_from_wiki": sum(c.source == "wiki" for _, lst in all_lists for c in lst),
        "mean_first_answer_count": round(sum(lst[0].count for _, lst in all_lists) / max(len(all_lists), 1), 2),
    }
    if args.control:
        firsts = control_firsts([args.control / "train.jsonl", args.control / "valid.jsonl"])
        covered = [(row, lst) for row, lst in all_lists if row["prompt"] in firsts]
        differ = sum(lst[0].key not in firsts[row["prompt"]] for row, lst in covered)
        stats["vs_control"] = {"lists_on_control_prompts": len(covered), "first_differs": differ,
                               "first_differs_share": round(differ / len(covered), 3) if covered else None}
    to_rows = lambda pairs: [to_row(row["prompt"], lst) for row, lst in pairs]  # noqa: E731
    return to_rows(train_rows), to_rows(valid_rows), stats, all_lists


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pool", type=Path, default=ROOT / "data/sft/pools/rft_clean657_it100_train657.jsonl")
    ap.add_argument("--output", type=Path, default=ROOT / "data/sft/rft_dc_first")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--monitor", type=int, default=24, help="prompts held out into valid.jsonl")
    ap.add_argument("--max-lists-per-prompt", type=int, default=2)
    ap.add_argument("--early-months-max", type=int, default=1, help="list cap for Jul-Aug prompts")
    ap.add_argument("--prefer", choices=["common", "rare"], default="common",
                    help="first answer among top-tier candidates: most produced (E) or rarely produced")
    ap.add_argument("--rare-max", type=int, default=3, help="max sample count for --prefer rare")
    ap.add_argument("--tie-margin", type=int, default=1,
                    help="first-answer counts within this many samples of the top count are a tie, broken at random")
    ap.add_argument("--include-no-dc", action=argparse.BooleanOptionalAction, default=True,
                    help="one list led by the best valid answer for prompts with no Deep Cut+")
    ap.add_argument("--wiki", action="store_true", help="count off-sheet Wikipedia titles on small sheets as Deep Cuts")
    ap.add_argument("--wiki-max-sheet", type=int, default=1000)
    ap.add_argument("--wiki-cache", type=Path, default=ROOT / "data/cache/wiki_cache.sqlite")
    ap.add_argument("--control", type=Path, default=ROOT / "data/sft/rft_clean657",
                    help="control's training data dir, to report how often the first answer changes")
    ap.add_argument("--limit", type=int, help="use only the first N pool prompts (dry runs)")
    ap.add_argument("--examples", type=int, default=0, help="print N sample lists and wiki-accepted answers")
    args = ap.parse_args(argv)
    if args.max_lists_per_prompt < 1:
        ap.error("--max-lists-per-prompt must be at least 1")
    if args.output.exists():
        ap.error(f"output directory already exists: {args.output}")
    return args


def main(argv=None, wiki_check=None):
    args = parse_args(argv)
    rows = read_pool(args.pool)[:args.limit]
    wiki, wiki_stats = None, None
    if args.wiki:
        lookup = None
        if wiki_check is None:
            lookup = WikiTitles(args.wiki_cache)
            wiki_check = lookup.check
        wiki, wiki_stats = wiki_accept(rows, wiki_check, args.wiki_max_sheet)
        if lookup is not None:
            wiki_stats["network_requests"] = lookup.requests
    train, valid, stats, all_lists = build(rows, args, wiki)
    if not train:
        raise SystemExit("no training lists")
    if wiki_stats is not None:
        used = {c.key for _, lst in all_lists for c in lst if c.source == "wiki"}
        wiki_stats["accepted_answers"] = sum(map(len, wiki.values()))
        wiki_stats["accepted_used_in_lists"] = len(used)
        wiki_stats["lists_led_by_wiki"] = sum(lst[0].source == "wiki" for _, lst in all_lists)
        stats["wiki"] = wiki_stats

    args.output.mkdir(parents=True)
    for name, data in (("train.jsonl", train), ("valid.jsonl", valid)):
        with (args.output / name).open("x") as f:
            f.writelines(json.dumps(r) + "\n" for r in data)
    print(json.dumps(stats, indent=1))
    if args.examples:
        for row, lst in all_lists[:args.examples]:
            print(row["key"], row["prompt"], "|", " ; ".join(f"{c.text} ({c.tier[:4]},{c.source[0]},{c.count})"
                                                             for c in lst))
        if wiki:
            for key, texts in list(wiki.items())[:args.examples]:
                if texts:
                    print("wiki", key, sorted(texts))
    return stats


if __name__ == "__main__":
    main()
