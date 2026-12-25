"""A local HTML page listing every daily prompt, each model's answer and its verdict.

The page quotes prompts and player answers, so it stays out of git (this repo is public; see the dataset's DATA-NOTICE.md).
"""

import datetime as dt
from html import escape

from krillion.daily import LABELS, METRICS, player_uncommon, suggestions

CSS = """
:root { color-scheme: light dark; --bg:#fff; --fg:#1c2024; --mut:#60646c; --line:#e0e1e6; --rare:#0b6e4f; --common:#2b5fb8;
  --miss:#a8321f; --todo:#8a5a00; }
@media (prefers-color-scheme: dark) { :root { --bg:#15171a; --fg:#edeef0; --mut:#a0a5ad; --line:#30343a; --rare:#5cd0a4;
  --common:#8db4ff; --miss:#ff9c8a; --todo:#f0c05a; } }
body { font:15px/1.5 system-ui,sans-serif; background:var(--bg); color:var(--fg); max-width:1100px; margin:0 auto; padding:24px 16px; }
h1 { font-size:24px; margin:0 0 4px; } h2 { font-size:18px; margin:32px 0 8px; } p { margin:4px 0; }
.mut, small { color:var(--mut); } small { display:block; font-size:13px; }
.scroll { overflow-x:auto; } table { border-collapse:collapse; width:100%; }
th,td { text-align:left; vertical-align:top; padding:8px 10px; border-bottom:1px solid var(--line); min-width:130px; }
th { font-size:13px; color:var(--mut); } .n { font-variant-numeric:tabular-nums; }
.v { font-weight:600; font-size:13px; } .rare{color:var(--rare)} .common{color:var(--common)} .miss{color:var(--miss)} .todo{color:var(--todo)}
.sum th, .sum td { min-width:0; }
.bar { display:flex; gap:12px; flex-wrap:wrap; margin:16px 0; } select { font:inherit; padding:4px 8px; }
"""

JS = """
const v=document.getElementById('v'), m=document.getElementById('m');
function apply(){ document.querySelectorAll('section').forEach(s=>{ let any=false;
  s.querySelectorAll('tbody tr').forEach(r=>{ const cells=[...r.querySelectorAll('td[data-v]')];
    const show=!v.value||cells.some(c=>(!m.value||c.dataset.m===m.value)&&c.dataset.v===v.value);
    r.hidden=!show; any=any||show; }); s.hidden=!any; }); }
v.onchange=m.onchange=apply;
"""


def verdict(prompt, answer, scored):
    """(filter value, CSS class, headline, detail) for one answer."""
    review = prompt.reviews.get(answer, {})
    if scored["found@1"]:
        share = 100 * scored["share"]
        detail = f"{share:.2f}% of player answers" if share >= 0.01 else "under 0.01% of player answers"
        if review.get("match"):
            detail += f', counted as "{review["match"]}"'
        return ("rare", "rare", "Rare match", detail) if scored["uncommon@1"] else ("common", "common", "Common match", detail)
    if "label" in review:
        return f"miss-{review['label']}", "miss", "No match", LABELS[review["label"]]
    return "todo", "todo", "Needs review", "closest: " + ", ".join(suggestions(prompt, answer, 3))


def render_page(rows, scores, prompts):
    models = list(scores)
    answers = {(r["name"], r["key"]): r["answer"] for r in rows}
    days = sorted({k[:10] for s in scores.values() for k in s}, reverse=True)
    out = [
        "<!doctype html><html lang=en><meta charset=utf-8><meta name=viewport content='width=device-width'>",
        f"<title>Krillion daily results</title><style>{CSS}</style><h1>Krillion daily results</h1>",
        f"<p class=mut>Newest day in the data: {max(p.date for p in prompts.values())}. Updated "
        f"{dt.datetime.now():%b %-d, %H:%M}.</p>",
        "<p class=mut>Rare match: players also gave it, in under 0.5% of their answers. Common match: more often than "
        "that. No match: no player gave it, which doesn't always mean it's wrong.</p>",
        "<div class=scroll><table class=sum><thead><tr><th>Model<th>Prompts<th>Matched<th>Rare match"
        + "".join(f"<th>No match: {escape(t)}" for t in LABELS.values()) + "<th>Needs review</thead><tbody>",
    ]
    for name in models:
        s = scores[name]
        kinds = [verdict(prompts[k], answers[name, k], v)[0] for k, v in s.items()]
        rates = "".join(f"<td>{100 * sum(v[metric] for v in s.values()) / len(s):.1f}%" for metric in METRICS)
        out.append(f"<tr class=n><td>{escape(name)}<td>{len(s)}{rates}"
                   + "".join(f"<td>{kinds.count('miss-' + c)}" for c in LABELS) + f"<td>{kinds.count('todo')}")
    keys = {k for s in scores.values() for k in s}
    players = sum(player_uncommon(prompts[k]) for k in keys) / len(keys)
    options = [("rare", "Rare match"), ("common", "Common match"),
               *((f"miss-{c}", f"No match: {t}") for c, t in LABELS.items()), ("todo", "Needs review")]
    out += [f"<tr class=n><td>Average player<td>{len(keys)}<td>-<td>{100 * players:.1f}%" + "<td>-" * (len(LABELS) + 1),
            "</table></div><div class=bar><label>Show <select id=v><option value=''>all prompts",
            *(f"<option value='{a}'>{escape(b)}" for a, b in options),
            "</select></label><label>from <select id=m><option value=''>any model",
            *(f"<option>{escape(n)}" for n in models), "</select></label></div>"]
    for day in days:
        out.append(f"<section><h2>{dt.date.fromisoformat(day):%A, %b %-d}</h2><div class=scroll><table><thead><tr><th>Prompt"
                   + "".join(f"<th>{escape(n)}" for n in models) + "<th>What players said most</thead><tbody>")
        for key in sorted(k for k in keys if k.startswith(day)):
            p = prompts[key]
            cells = []
            for name in models:
                if key not in scores[name]:
                    cells.append("<td>-")
                    continue
                answer = answers[name, key]
                kind, css, title, detail = verdict(p, answer, scores[name][key])
                cells.append(f"<td data-v='{kind}' data-m='{escape(name, quote=True)}'>{escape(answer) or '(empty)'}"
                             f"<small><span class='v {css}'>{title}</span> {escape(detail)}</small>")
            total = sum(p.counts.values())
            top = sorted(p.counts, key=lambda a: -p.counts[a])[:3]
            common = ", ".join(f"{a} ({100 * p.counts[a] / total:.0f}%)" for a in top)
            out.append(f"<tr><td>{escape(p.prompt)}{''.join(cells)}<td class=mut>{escape(common)}")
        out.append("</table></div></section>")
    return "\n".join(out) + f"<script>{JS}</script></html>\n"
