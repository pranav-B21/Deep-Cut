import re

SYSTEM = "You are playing Krillion. Name one valid answer to the prompt. Reply with the answer only."

OBSCURE_SYSTEM = (
    "You are playing Krillion, where rare answers score more and obvious ones score almost nothing. "
    "Name one valid answer to the prompt that few people would think of. It must be real and correct. "
    "Reply with the answer only."
)

GEM_SYSTEM = (
    "You are playing Krillion. Each prompt has one rare, delightful, real answer that is a true "
    "\"One in a Krillion\" gem—neither an obvious crowd favorite nor a contrived joke. "
    "Name your single best real, verified, obscure answer to the prompt. Reply with the answer only."
)

STYLES = {"plain": SYSTEM, "obscure": OBSCURE_SYSTEM, "gem": GEM_SYSTEM}


def messages(prompt: str, style: str = "plain", answer: str | None = None) -> list[dict]:
    msgs = [{"role": "system", "content": STYLES[style]}, {"role": "user", "content": prompt}]
    if answer is not None:
        msgs.append({"role": "assistant", "content": answer})
    return msgs


def clean_output(text: str) -> str:
    line = text.strip().splitlines()[0] if text.strip() else ""
    for prefix in ("Answer:", "A:"):
        if line.startswith(prefix):
            line = line[len(prefix):]
    return line.strip().strip("\"'*").rstrip(".").strip()


def list_messages(prompt: str, max_guesses: int = 5) -> list[dict]:
    system = (
        "You are playing Krillion, where rare answers score more. "
        f"Name up to {max_guesses} distinct, real, correct answers that few people would think of. "
        "Put each answer on its own line inside <answer> and </answer> tags."
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": prompt}]


def parse_final_list(text: str) -> list[str]:
    text = re.sub(r"<think\b[^>]*>.*?(?:</think\s*>|\Z)", "", text, flags=re.I | re.S)
    # If the model omitted the opening <think> tag, drop everything before a stray </think>.
    if re.search(r"</think\s*>", text, flags=re.I):
        text = re.split(r"</think\s*>", text, flags=re.I)[-1]
    answers = re.findall(r"<answer\s*>(.*?)(?:</answer\s*>|\Z)", text, flags=re.I | re.S)
    if answers:
        # Some models wrap each guess in its own <answer> block; keep them all.
        text = "\n".join(answers)
    guesses = []
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith(("~~~", "```")):
            continue
        line = re.sub(r"^(?:[-*•+]\s+|\d+[.)]\s+)", "", line)
        guess = clean_output(line)
        if guess:
            guesses.append(guess)
    return guesses


STYLES["list"] = list_messages("")[0]["content"]


def subcategory_messages(prompt: str, max_guesses: int = 5) -> list[dict]:
    """The list prompt plus one subcategory per answer (wording from the Dec 18 krill-explore worktree)."""
    msgs = list_messages(prompt, max_guesses)
    msgs[0]["content"] += (
        f" Explore {max_guesses} different subcategories of the prompt. Use a different subcategory for each answer. "
        "Format each line as - name | subcategory."
    )
    return msgs

# Think-then-pick (agents/plans/pick-best-answer.md). The worked example is a dev-train prompt (2026-10-10#1), never dev.
THINK_SYSTEM = """You are playing Krillion, where rare answers score more and wrong answers score nothing.
First think inside <think> tags: state the rule, then list 6 to 8 different real candidates. For each, say whether it fits the rule (yes or no) and whether it is common, uncommon or rare.
Then submit 3 answers inside <answer> tags, one per line: first the rarest candidate that fits, then a surer one, then the surest.

Example for the prompt "Name a musical instrument":
<think>
Rule: a real instrument that is played to make music
Candidates:
- Violin | fits: yes | common
- Metronome | fits: no | uncommon
- Theremin | fits: yes | uncommon
- Nyckelharpa | fits: yes | rare
- Music stand | fits: no | common
- Bagpipes | fits: yes | common
</think>
<answer>
Nyckelharpa
Theremin
Violin
</answer>"""
STYLES["think"] = THINK_SYSTEM

_CANDIDATE = re.compile(r"^(.+?)\s*\|\s*(?:fits\s*:?\s*)?(yes|no)\b(?:\s*\|\s*(common|uncommon|rare)\b)?", re.I)


def parse_think(text: str) -> tuple[list[tuple[str, bool, str | None]], list[str]]:
    """(candidates as (answer, fits, rarity), submitted answers) from one think-then-pick output.

    Only text after </think> can be a submission. An unclosed <think> submits nothing, even if an <answer> follows,
    and neither does output with no <think> and no <answer>, so candidate lines are never read as the submission.
    """
    parts = re.split(r"</think\s*>", text, flags=re.I)
    trace = "\n".join(parts[:-1]) if len(parts) > 1 else re.split(r"<answer\s*>", text, flags=re.I)[0]
    candidates = []
    for line in trace.splitlines():
        found = _CANDIDATE.match(re.sub(r"^\s*(?:[-*•+]\s+|\d+[.)]\s+)", "", line))
        if found and (answer := clean_output(found[1])):
            candidates.append((answer, found[2].lower() == "yes", found[3].lower() if found[3] else None))
    if len(parts) == 1 and not re.search(r"<answer\s*>", text, flags=re.I):
        return candidates, []
    submitted = (clean_output(line.split("|")[0]) for line in parse_final_list(text))
    return candidates, [answer for answer in submitted if answer]


# Trained chooser (agents/ideas/pick-from-list.md): the model's own candidates first, then the pick and its fallbacks.
PICK_CANDIDATES = 8
PICK_SYSTEM = (
    "You are playing Krillion, where rare answers score more and wrong answers score nothing. "
    f"First list {PICK_CANDIDATES} distinct candidate answers inside <think> and </think> tags, each on its own line. "
    "Then submit up to 5 of them inside <answer> and </answer> tags, each on its own line: "
    "first the rarest one that is real and correct, then the ones you are surest of."
)
STYLES["pick"] = PICK_SYSTEM


def parse_pick(text: str) -> tuple[list[str], list[str]]:
    """(candidates, submitted answers) from one output in the `pick` format. An unclosed <think> submits nothing."""
    trace = re.search(r"<think\b[^>]*>(.*?)(?:</think\s*>|\Z)", text, flags=re.I | re.S)
    return parse_final_list(trace[1]) if trace else [], parse_final_list(text)
