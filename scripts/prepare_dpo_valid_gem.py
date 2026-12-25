"""Build on-policy DPO pairs (validity, rarity, gem taste) from a model's own answer pool on dev-train prompts.

Input is a pool from scripts/sample_pool.py (one line per dev-train prompt with the model's list completions and
each answer's strict / semi_strict sheet match). Output rows use scripts/dpo_train.py's format: chosen and rejected
are full list completions "<answer>\\n- X\\n- ...\\n</answer>" that differ only in the FIRST answer; the tail is the
same list of the model's own other valid answers in both.

Pair types (see agents/ideas/dpo-valid-gem.md):
- V (validity, anchor): chosen = own strict-valid answer (Deep Cut+ preferred); rejected = own answer with no
  semi_strict (or fuzzy) sheet match on a sheet with >= --v-min-sheet answers AND no Wikipedia page under that title
  (redirects followed; disambiguation pages and invalid titles count as uncertain and the answer is skipped).
  Off-sheet answers that start with punctuation (list-format debris) are skipped too.
- R (rarity, anchor): chosen = own Deep Cut+ (strict), rejected = own Plankton / Too Clever / Schooler (strict).
- G (taste, no anchor): chosen = the sheet's gem(s) (krillion tier), rejected = own strict Deep Cut (not the gem).
  Capped at --g-share of all pairs (seeded selection).

Only dev-train prompts are used: pool keys must be a subset of data/dev.json "train" and survive
prepare_dpo.load_clean_train_sheets (which drops train prompts whose text matches a held-out prompt).

Wikipedia requests use the User-Agent "KrillionResearch/0.1", at most one request per second, with back-off on 429/503,
<= 50 titles per request, and a JSON cache (--wiki-cache).
"""

import argparse
import json
import random
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

from krillion.data import ROOT
from krillion.match import SheetMatcher, normalize

WIKI_API = "https://en.wikipedia.org/w/api.php"
USER_AGENT = "KrillionResearch/0.1"
DEEP_PLUS = {"deepcut", "krillion"}
COMMON = {"plankton", "tooclever", "schooler"}
MAX_TAIL = 4


# ---------------------------------------------------------------- Wikipedia title check

def title_variants(text: str) -> list[str]:
    """Spellings to try: as given, sentence case, title case (Wikipedia only folds the first letter)."""
    t = " ".join(text.split())
    out = []
    for v in (t, t[:1].upper() + t[1:].lower(), t.title()):
        if v and v not in out:
            out.append(v)
    return out


def parse_query(titles: list[str], data: dict) -> dict[str, str]:
    """Map each requested title to exists / missing / disambig / invalid from an action=query response."""
    q = data.get("query", {})
    normalized = {d["from"]: d["to"] for d in q.get("normalized", [])}
    redirects = {d["from"]: d["to"] for d in q.get("redirects", [])}
    pages = {}
    for p in q.get("pages", []):
        if p.get("invalid"):
            status = "invalid"
        elif p.get("missing"):
            status = "missing"
        elif "disambiguation" in (p.get("pageprops") or {}):
            status = "disambig"
        else:
            status = "exists"
        pages[p.get("title")] = status
    out = {}
    for t in titles:
        cur = normalized.get(t, t)
        seen = set()
        while cur in redirects and cur not in seen:
            seen.add(cur)
            cur = redirects[cur]
        out[t] = pages.get(cur, "invalid")
    return out


def http_get_json(url: str, max_retries: int = 6) -> dict:
    for attempt in range(max_retries):
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            if exc.code in (429, 503) and attempt + 1 < max_retries:
                ra = exc.headers.get("Retry-After")
                delay = float(ra) if ra and ra.isdigit() else 2.0 * (2 ** attempt)
                print(f"  wikipedia {exc.code}, backing off {delay:.0f}s", flush=True)
                time.sleep(min(delay, 60.0))
                continue
            raise
    raise RuntimeError("unreachable")


class TitleChecker:
    """Batched, cached, rate-limited Wikipedia title-existence lookups."""

    def __init__(self, cache_path: Path | None, fetch=http_get_json, min_interval: float = 1.0, batch: int = 50):
        self.cache_path = cache_path
        self.fetch = fetch
        self.min_interval = min_interval
        self.batch = min(batch, 50)
        self.cache: dict[str, str] = {}
        if cache_path and cache_path.exists():
            self.cache = json.loads(cache_path.read_text())
        self.requests = 0
        self._last = 0.0

    def _save(self):
        if self.cache_path:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.cache_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(self.cache))
            tmp.replace(self.cache_path)

    def status(self, titles) -> dict[str, str]:
        todo = []
        for t in dict.fromkeys(titles):
            if t in self.cache:
                continue
            # '|' separates titles in the API; over-long titles are invalid anyway.
            if not t or "|" in t or len(t.encode()) > 255:
                self.cache[t] = "invalid"
            else:
                todo.append(t)
        for i in range(0, len(todo), self.batch):
            chunk = todo[i:i + self.batch]
            wait = self.min_interval - (time.monotonic() - self._last)
            if wait > 0:
                time.sleep(wait)
            params = {"action": "query", "format": "json", "formatversion": "2", "redirects": "1",
                      "prop": "pageprops", "ppprop": "disambiguation", "titles": "|".join(chunk)}
            data = self.fetch(f"{WIKI_API}?{urllib.parse.urlencode(params)}")
            self._last = time.monotonic()
            self.requests += 1
            self.cache.update(parse_query(chunk, data))
            self._save()
        return {t: self.cache[t] for t in titles}

    def answer_status(self, answers) -> dict[str, str]:
        """exists if any spelling has a page; else uncertain if any is disambig/invalid; else missing."""
        variants = {a: title_variants(a) for a in answers}
        flat = self.status([v for vs in variants.values() for v in vs])
        out = {}
        for a, vs in variants.items():
            st = [flat[v] for v in vs]
            if not st:
                out[a] = "uncertain"
            elif "exists" in st:
                out[a] = "exists"
            elif any(s in ("disambig", "invalid") for s in st):
                out[a] = "uncertain"
            else:
                out[a] = "missing"
        return out


# ---------------------------------------------------------------- pool parsing

def load_pool(path: Path, limit: int | None = None) -> list[dict]:
    """Read complete JSON lines; tolerate a half-written last line (the pool may still be growing)."""
    rows = []
    with path.open() as f:
        for line in f:
            if not line.endswith("\n"):
                break
            if line.strip():
                rows.append(json.loads(line))
            if limit and len(rows) >= limit:
                break
    return rows


def summarize_prompt(row: dict, matcher: SheetMatcher | None = None) -> dict:
    """Group the model's answers by identity: valid answers by sheet entry, others by normalized text."""
    valid: dict[str, dict] = {}
    invalid: dict[str, dict] = {}
    for comp in row["completions"]:
        for a in comp["answers"]:
            text = a["text"].strip()
            if not text:
                continue
            s = a.get("strict")
            if s:
                ident = normalize(s["answer"])
                rec = valid.setdefault(ident, {"tier": s["tier"], "score": s["score"], "forms": Counter(),
                                               "sheet": s["answer"]})
                rec["forms"][text] += 1
            elif a.get("semi_strict") is None:
                ident = normalize(text)
                if not ident:
                    continue
                rec = invalid.setdefault(ident, {"forms": Counter()})
                rec["forms"][text] += 1
    for d in (valid, invalid):
        for rec in d.values():
            rec["count"] = sum(rec["forms"].values())
            rec["text"] = rec["forms"].most_common(1)[0][0]
    if matcher is not None:  # drop near-misses the fuzzy matcher would accept: likely real, just misspelled
        for ident in [i for i, r in invalid.items() if matcher.lookup(r["text"], mode="fuzzy")]:
            invalid[ident]["fuzzy"] = True
    return {"valid": valid, "invalid": invalid}


def by_count(items: dict, rng: random.Random) -> list[str]:
    keys = sorted(items)
    rng.shuffle(keys)
    return sorted(keys, key=lambda k: -items[k]["count"])  # stable: random tie-break


def make_tail(row: dict, exclude: set[str], rng: random.Random) -> list[str]:
    """The model's own valid answers from one of its completions on this prompt, minus the pair's first answers."""
    comps = list(row["completions"])
    rng.shuffle(comps)
    for comp in comps:
        tail, seen = [], set(exclude)
        for a in comp["answers"]:
            s = a.get("strict")
            if not s:
                continue
            ident = normalize(s["answer"])
            if ident in seen or normalize(a["text"]) in exclude:
                continue
            seen.add(ident)
            tail.append(a["text"].strip())
        if tail:
            return tail[:MAX_TAIL]
    return []


def format_list(answers: list[str]) -> str:
    return "<answer>\n" + "".join(f"- {a}\n" for a in answers) + "</answer>"


# ---------------------------------------------------------------- pair building

def build_pairs(
    pool: list[dict],
    gems: dict[str, list[str]],
    checker,
    *,
    sheets: dict | None = None,
    max_per_prompt: int = 3,
    g_share: float = 0.33,
    v_min_sheet: int = 1000,
    v_candidates: int = 10,
    seed: int = 0,
):
    """Return (pairs, stats). `checker(list_of_answers) -> {answer: exists|missing|uncertain}`."""
    rng = random.Random(seed)
    stats = Counter()
    pairs = {"V": [], "R": [], "G": []}
    summaries = {}

    for row in pool:
        matcher = SheetMatcher(sheets[row["key"]]) if sheets and row["key"] in sheets else None
        summaries[row["key"]] = summarize_prompt(row, matcher)

    # V: collect candidates first so Wikipedia lookups are batched across prompts.
    v_cands: dict[str, list[str]] = {}
    for row in pool:
        if row["sheet_size"] < v_min_sheet:
            continue
        stats["v_prompts_eligible"] += 1
        inv = summaries[row["key"]]["invalid"]
        stats["v_fuzzy_skipped"] += sum(1 for r in inv.values() if r.get("fuzzy"))
        # list debris like "--Goliath frog" is a format slip, not an invention: leave it out of V
        junk = {i for i, r in inv.items() if not r["text"][:1].isalnum()}
        stats["v_format_skipped"] += len(junk)
        ranked = [i for i in by_count(inv, rng) if not inv[i].get("fuzzy") and i not in junk]
        v_cands[row["key"]] = ranked[:v_candidates]
    to_check = [summaries[k]["invalid"][i]["text"] for k, ids in v_cands.items() for i in ids]
    status = checker(to_check) if to_check else {}
    stats["v_candidates_checked"] = len(to_check)
    stats["v_removed_wiki_exists"] = sum(1 for t in to_check if status[t] == "exists")
    stats["v_skipped_uncertain"] = sum(1 for t in to_check if status[t] == "uncertain")
    stats["v_candidates_kept"] = sum(1 for t in to_check if status[t] == "missing")

    def emit(kind, row, chosen_first, rejected_first, chosen_tier, rejected_tier, exclude):
        tail = make_tail(row, exclude, rng)
        pairs[kind].append({
            "key": row["key"],
            "prompt": row["prompt"],
            "style": "list",
            "chosen": format_list([chosen_first] + tail),
            "rejected": format_list([rejected_first] + tail),
            "chosen_raw": chosen_first,
            "rejected_raw": rejected_first,
            "chosen_tier": chosen_tier,
            "rejected_tier": rejected_tier,
            "tail": tail,
            "pair_type": kind,
            "sheet_size": row["sheet_size"],
            "anchor": kind != "G",
        })

    for row in pool:
        key = row["key"]
        valid = summaries[key]["valid"]
        deep = [i for i in by_count(valid, rng) if valid[i]["tier"] in DEEP_PLUS]
        common = [i for i in by_count(valid, rng) if valid[i]["tier"] in COMMON]
        deep_only = [i for i in deep if valid[i]["tier"] == "deepcut"]

        # V
        if key in v_cands:
            inv = summaries[key]["invalid"]
            rejected = [i for i in v_cands[key] if status[inv[i]["text"]] == "missing"][:max_per_prompt]
            if deep:
                pool_ch = deep
            else:  # fall back to the best-scoring valid answers the model gave
                best = max((v["score"] for v in valid.values()), default=None)
                pool_ch = [i for i in by_count(valid, rng) if valid[i]["score"] == best]
            if rejected and pool_ch:
                chosen = rng.sample(pool_ch, len(pool_ch))
                for n, r in enumerate(rejected):
                    c = chosen[n % len(chosen)]
                    emit("V", row, valid[c]["text"], inv[r]["text"], valid[c]["tier"], "invented", {c, r})

        # R
        if deep and common:
            chosen = rng.sample(deep, len(deep))
            for n, r in enumerate(common[:max_per_prompt]):
                c = chosen[n % len(chosen)]
                emit("R", row, valid[c]["text"], valid[r]["text"], valid[c]["tier"], valid[r]["tier"], {c, r})

        # G
        gem_list = [g for g in gems.get(key, [])]
        if gem_list and deep_only:
            gem_ids = {normalize(g) for g in gem_list}
            rej = [i for i in deep_only if i not in gem_ids][:max_per_prompt]
            for n, r in enumerate(rej):
                g = gem_list[n % len(gem_list)]
                emit("G", row, g, valid[r]["text"], "krillion", "deepcut", {normalize(g), r})

    stats["g_before_cap"] = len(pairs["G"])
    n_anchor = len(pairs["V"]) + len(pairs["R"])
    if g_share < 1.0:
        g_max = int(g_share / (1.0 - g_share) * n_anchor) if g_share > 0 else 0
        if len(pairs["G"]) > g_max:
            pairs["G"] = rng.sample(pairs["G"], g_max)
    out = pairs["V"] + pairs["R"] + pairs["G"]
    rng.shuffle(out)

    for kind, rows in pairs.items():
        stats[f"pairs_{kind}"] = len(rows)
        stats[f"prompts_{kind}"] = len({r["key"] for r in rows})
    stats["pairs_total"] = len(out)
    stats["prompts_total"] = len({r["key"] for r in out})
    stats["pool_prompts"] = len(pool)
    return out, dict(stats)


# ---------------------------------------------------------------- main

def assert_train_only(keys, dev_file: dict):
    train = set(dev_file["train"])
    extra = set(keys) - train
    if extra:
        raise SystemExit(f"Pool has {len(extra)} keys outside data/dev.json train, e.g. {sorted(extra)[:3]}")
    held = set(dev_file["dev"]) | set(dev_file.get("dropped_near_duplicates", []))
    if set(keys) & held:
        raise SystemExit("Pool overlaps dev keys")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pool", type=Path, default=ROOT / "data/sft/pools/rft_clean657_it100_train657.jsonl")
    ap.add_argument("--output", type=Path, default=ROOT / "data/sft/dpo_valid_gem.jsonl")
    ap.add_argument("--max-per-prompt", type=int, default=3)
    ap.add_argument("--g-share", type=float, default=0.33)
    ap.add_argument("--v-min-sheet", type=int, default=1000)
    ap.add_argument("--v-candidates", type=int, default=10,
                    help="Most frequent off-sheet answers per prompt sent to the Wikipedia check")
    ap.add_argument("--wiki-cache", type=Path, default=ROOT / "data/cache/wiki_titles.json")
    ap.add_argument("--limit", type=int, help="Use only the first N pool prompts")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    if args.output.exists():
        ap.error(f"Output already exists, refusing to overwrite: {args.output}")
    if not 0.0 <= args.g_share < 1.0:
        ap.error("--g-share must be in [0, 1)")

    from scripts.prepare_dpo import load_clean_train_sheets

    pool = load_pool(args.pool, args.limit)
    dev_file = json.loads((ROOT / "data/dev.json").read_text())
    assert_train_only([r["key"] for r in pool], dev_file)
    clean_keys, prompts, sheets = load_clean_train_sheets()
    clean = set(clean_keys)
    dropped = [r["key"] for r in pool if r["key"] not in clean]
    pool = [r for r in pool if r["key"] in clean]
    for r in pool:
        if r["prompt"] != prompts[r["key"]]:
            raise SystemExit(f"Prompt text mismatch for {r['key']}")
    gems = {k: sorted(a for a, (t, _) in sheets[k].items() if t == "krillion") for k in clean}

    checker = TitleChecker(args.wiki_cache)
    pairs, stats = build_pairs(
        pool, gems, checker.answer_status, sheets=sheets,
        max_per_prompt=args.max_per_prompt, g_share=args.g_share, v_min_sheet=args.v_min_sheet,
        v_candidates=args.v_candidates, seed=args.seed,
    )
    stats["pool_dropped_not_clean"] = len(dropped)
    stats["wikipedia_requests"] = checker.requests

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as f:
        for row in pairs:
            f.write(json.dumps(row) + "\n")
    stats.update({"output": str(args.output), "pool": str(args.pool), "seed": args.seed,
                  "g_share": args.g_share, "max_per_prompt": args.max_per_prompt, "v_min_sheet": args.v_min_sheet})
    print(json.dumps(stats, indent=2))
    if not pairs:
        print("warning: no pairs built", file=sys.stderr)


if __name__ == "__main__":
    main()
