"""Rich multi-style zero-leakage paraphrase generator (V2) for LIBERO's 40 standard tasks.

Addresses the V1 Language Instructions bottleneck (35.0%) by covering:
  - Short imperative commands
  - Verbose multi-clause / conversational requests (30-90 tokens)
  - Passive-voice & goal-state framings ("ensure that X ends up inside Y")
  - Two-sentence step-by-step decompositions
  - Rich object/location attribute synonyms and symmetric clause reordering

Strictly derived from the 40 canonical `lerobot/libero` task strings (zero test leakage).
"""

from __future__ import annotations

import random
import re

from robust_vla.paraphrases import (
    CLOSE_VERBS,
    IN_PREPS,
    NEXT_TO_PREPS,
    ON_PREPS,
    PICK_VERBS,
    PLACE_VERBS,
    _sub_nouns,
    paraphrase_task as paraphrase_v1,
)

LONG_INTROS = [
    "Could you please help me tidy up the tabletop? Specifically, I would like you to ",
    "In this kitchen tabletop scene, your objective as the robotic manipulator is to ",
    "Look carefully at the items on the table and make sure you ",
    "I'm preparing the workspace right now—would you mind reaching over to ",
    "Starting from the current arm configuration, carefully plan a motion to ",
    "Here is your instruction for this trial: please ",
    "For the next manipulation step, locate the relevant item on the counter and ",
    "Take a moment to identify the target object in front of you, then ",
    "When you are ready, please execute the following tabletop action: ",
    "Let's organize the kitchen items cleanly. Go ahead and ",
]

LONG_OUTROS = [
    " without knocking over any nearby objects.",
    " so that everything is neatly arranged.",
    " cleanly and accurately.",
    " before finishing the task.",
    " while keeping the rest of the table undisturbed.",
    ", making sure it sits securely in place.",
    ". Thanks for your help!",
    ".",
]

GOAL_VERBS = [
    "make sure",
    "ensure that",
    "arrange things so that",
    "see to it that",
    "reposition the scene so that",
]


def _goal_state_phrase(obj: str, prep: str, dest: str, rng: random.Random) -> str:
    gv = rng.choice(GOAL_VERBS)
    p = rng.choice(IN_PREPS if prep == "in" else ON_PREPS)
    state = rng.choice([
        f"ends up {p} {dest}",
        f"sits neatly {p} {dest}",
        f"is placed neatly {p} {dest}",
        f"is moved {p} {dest}",
        f"is positioned {p} {dest}",
    ])
    return f"{gv} {obj} {state}"


def paraphrase_task_v2(task: str, rng: random.Random) -> str:
    """Generate a high-diversity short, medium, or long verbose paraphrase."""
    if rng.random() < 0.35:
        return paraphrase_v1(task, rng)

    t = task.strip()

    # Pattern 1: "pick up <OBJ> and place it <in|on> <DEST>"
    m = re.fullmatch(r"pick up (.+) and place it (in|on) (.+)", t)
    if m:
        obj = _sub_nouns(m.group(1), rng)
        obj = re.sub(r"\bnext to\b", lambda _: rng.choice(NEXT_TO_PREPS), obj)
        prep = m.group(2)
        dest = _sub_nouns(m.group(3), rng)
        pv = rng.choice(PICK_VERBS)
        plv = rng.choice(PLACE_VERBS)
        p = rng.choice(IN_PREPS if prep == "in" else ON_PREPS)

        style = rng.choice(["verbose", "two_sentence", "goal_state", "passive"])
        if style == "verbose":
            body = f"{pv} {obj} and {plv} it {p} {dest}"
            return f"{rng.choice(LONG_INTROS)}{body}{rng.choice(LONG_OUTROS)}"
        elif style == "two_sentence":
            return (
                f"Step 1: Locate and {pv} {obj}. "
                f"Step 2: Carry it over and {plv} it {p} {dest}{rng.choice(LONG_OUTROS)}"
            )
        elif style == "goal_state":
            body = _goal_state_phrase(obj, prep, dest, rng)
            return f"{rng.choice(LONG_INTROS)}{body}{rng.choice(LONG_OUTROS)}"
        else:
            return (
                f"The target item is {obj}; it needs to be lifted and set {p} {dest}"
                f"{rng.choice(LONG_OUTROS)}"
            )

    # Pattern 2: "put both <A> and <B> <in|on> <DEST>"
    m = re.fullmatch(r"put both (.+) and (.+) (in|on) (.+)", t)
    if m:
        a = _sub_nouns(m.group(1), rng)
        b = _sub_nouns(m.group(2), rng)
        prep = m.group(3)
        dest = _sub_nouns(m.group(4), rng)
        if rng.random() < 0.5:
            a, b = b, a
        pv = rng.choice(PICK_VERBS)
        plv = rng.choice(PLACE_VERBS)
        p = rng.choice(IN_PREPS if prep == "in" else ON_PREPS)
        style = rng.choice(["verbose", "two_sentence", "goal_state"])
        if style == "verbose":
            return (
                f"{rng.choice(LONG_INTROS)}{plv} both {a} and {b} {p} {dest}"
                f"{rng.choice(LONG_OUTROS)}"
            )
        elif style == "two_sentence":
            return (
                f"There are two objects to handle here: {a} and {b}. "
                f"Please {pv} each one and {plv} them both {p} {dest}{rng.choice(LONG_OUTROS)}"
            )
        else:
            return (
                f"{rng.choice(LONG_INTROS)}{rng.choice(GOAL_VERBS)} both {a} and {b} "
                f"end up {p} {dest}{rng.choice(LONG_OUTROS)}"
            )

    # Pattern 3: "<CLAUSE> and close it"
    m = re.fullmatch(r"(.+) and close it", t)
    if m:
        left = paraphrase_v1(m.group(1), rng).rstrip(".")
        cl = rng.choice(CLOSE_VERBS)
        style = rng.choice(["verbose", "two_sentence"])
        if style == "verbose":
            return f"{rng.choice(LONG_INTROS)}{left[0].lower() + left[1:]}, and afterwards {cl} it{rng.choice(LONG_OUTROS)}"
        cl_simple = rng.choice(["close", "shut"])
        return f"First, {left[0].lower() + left[1:]}. Once the object is inside, make sure to {cl_simple} it completely."

    # Pattern 4: Two clauses joined by " and (put|place|open|push|turn) "
    m = re.fullmatch(r"(.+?) and ((?:put|place|open|push|turn) .+)", t)
    if m:
        c1 = _sub_nouns(m.group(1), rng)
        c2 = _sub_nouns(m.group(2), rng)
        if rng.random() < 0.5:
            return f"This is a two-part task. First, {c1}. Next, {c2}{rng.choice(LONG_OUTROS)}"
        return f"{rng.choice(LONG_INTROS)}{c1}, and right after that {c2}{rng.choice(LONG_OUTROS)}"

    # Fallback: wrap V1 paraphrase with rich context
    base = paraphrase_v1(t, rng).rstrip(".")
    base = base[0].lower() + base[1:] if base else base
    return f"{rng.choice(LONG_INTROS)}{base}{rng.choice(LONG_OUTROS)}"
