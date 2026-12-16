"""Zero-leakage compositional language paraphrase generator for LIBERO's 40 standard tasks.

Derived strictly from the 40 canonical task strings in `lerobot/libero` without referencing
any LIBERO-plus test templates. Generates clean, grammatical verb/noun/preposition/phrasing
variations on the fly during training.
"""

from __future__ import annotations

import random
import re

PICK_VERBS = ["pick up", "grab", "lift", "take", "grasp", "fetch", "collect", "retrieve", "get"]
PLACE_VERBS = ["place", "put", "set", "drop", "move", "transfer", "deposit", "position"]
IN_PREPS = ["in", "into", "inside", "within"]
ON_PREPS = ["on", "onto", "on top of", "atop"]
NEXT_TO_PREPS = ["next to", "beside", "by", "adjacent to", "near"]
OPEN_VERBS = ["open", "pull open", "slide open", "open up"]
CLOSE_VERBS = ["close", "shut", "push shut"]
PUSH_VERBS = ["push", "slide", "shove", "nudge", "move"]
TURN_ON_VERBS = ["turn on", "switch on", "activate", "power on", "start"]

PREFIXES = [
    "",
    "",
    "",
    "please ",
    "could you ",
    "can you please ",
    "go ahead and ",
    "i need you to ",
    "robot, ",
    "kindly ",
    "your task is to ",
]
SUFFIXES = ["", "", "", ".", " please", " carefully"]

NOUN_SYNONYMS: dict[str, list[str]] = {
    "the yellow and white mug": [
        "the yellow and white mug",
        "the yellow-and-white cup",
        "the two-tone mug",
        "the yellow mug",
    ],
    "the black bowl": ["the black bowl", "the dark bowl", "that black bowl", "the black dish"],
    "the white mug": ["the white mug", "the white cup", "the plain white mug"],
    "the left plate": ["the left plate", "the plate on the left", "the left-hand plate"],
    "the right plate": ["the right plate", "the plate on the right", "the right-hand plate"],
    "the cream cheese box": ["the cream cheese box", "the box of cream cheese", "the cream cheese"],
    "the chocolate pudding": ["the chocolate pudding", "the pudding box", "the chocolate pudding box"],
    "the salad dressing": ["the salad dressing", "the dressing bottle", "the bottle of salad dressing"],
    "the alphabet soup": ["the alphabet soup", "the soup can", "the can of alphabet soup"],
    "the tomato sauce": ["the tomato sauce", "the tomato sauce can", "the can of tomato sauce"],
    "the orange juice": ["the orange juice", "the juice carton", "the orange juice carton"],
    "the cream cheese": ["the cream cheese", "the cream cheese box", "the box of cream cheese"],
    "the wine bottle": ["the wine bottle", "the bottle of wine", "the wine"],
    "the wooden cabinet": ["the wooden cabinet", "the cabinet", "the wood cabinet"],
    "the cookie box": ["the cookie box", "the box of cookies", "the cookies"],
    "the bbq sauce": ["the bbq sauce", "the barbecue sauce", "the bbq sauce bottle"],
    "both moka pots": ["both moka pots", "the two moka pots", "both coffee pots", "both espresso pots"],
    "the moka pot": ["the moka pot", "the coffee pot", "the espresso pot"],
    "the top drawer": ["the top drawer", "the upper drawer", "the uppermost drawer"],
    "the middle drawer": ["the middle drawer", "the center drawer", "the second drawer"],
    "the bottom drawer": ["the bottom drawer", "the lowest drawer", "the lower drawer"],
    "the microwave": ["the microwave", "the microwave oven"],
    "the ketchup": ["the ketchup", "the ketchup bottle", "the bottle of ketchup"],
    "the butter": ["the butter", "the stick of butter", "the butter box"],
    "the basket": ["the basket", "the woven basket", "the bin", "the storage basket"],
    "the ramekin": ["the ramekin", "the small ramekin", "the small dish"],
    "the cabinet": ["the cabinet", "the drawer cabinet", "the wooden cabinet"],
    "the plate": ["the plate", "the white plate", "that plate"],
    "the stove": ["the stove", "the stovetop", "the burner", "the cooktop"],
    "the bowl": ["the bowl", "that bowl", "the dish"],
    "the milk": ["the milk", "the milk carton", "the carton of milk"],
    "the rack": ["the rack", "the wine rack", "the shelf"],
    "the book": ["the book", "the textbook", "that book"],
    "the caddy": ["the caddy", "the desk organizer", "the organizer caddy"],
}

# Build a single longest-match regex so replacements never overlap or double-substitute
_NOUN_PATTERN = re.compile(
    "|".join(re.escape(k) for k in sorted(NOUN_SYNONYMS.keys(), key=len, reverse=True))
)


def _sub_nouns(text: str, rng: random.Random) -> str:
    def _repl(match: re.Match) -> str:
        key = match.group(0)
        if rng.random() < 0.75:
            return rng.choice(NOUN_SYNONYMS[key])
        return key

    return _NOUN_PATTERN.sub(_repl, text)


def paraphrase_task(task: str, rng: random.Random) -> str:
    """Return a clean, semantically equivalent paraphrase of a LIBERO task instruction."""
    t = task.strip()

    # Pattern 1: "pick up <OBJ> and place it <in|on> <DEST>"
    m = re.fullmatch(r"pick up (.+) and place it (in|on) (.+)", t)
    if m:
        obj, prep, dest = _sub_nouns(m.group(1), rng), m.group(2), _sub_nouns(m.group(3), rng)
        obj = re.sub(r"\bnext to\b", lambda _: rng.choice(NEXT_TO_PREPS), obj)
        p_verb = rng.choice(PICK_VERBS)
        pl_verb = rng.choice(PLACE_VERBS)
        p_prep = rng.choice(IN_PREPS if prep == "in" else ON_PREPS)
        template = rng.choice([
            f"{p_verb} {obj} and {pl_verb} it {p_prep} {dest}",
            f"{pl_verb} {obj} {p_prep} {dest}",
            f"first {p_verb} {obj}, then {pl_verb} it {p_prep} {dest}",
            f"take {obj} and {pl_verb} it {p_prep} {dest}",
        ])
        return _decorate(template, rng)

    # Pattern 2: "put both <A> and <B> <in|on> <DEST>"
    m = re.fullmatch(r"put both (.+) and (.+) (in|on) (.+)", t)
    if m:
        a, b, prep, dest = _sub_nouns(m.group(1), rng), _sub_nouns(m.group(2), rng), m.group(3), _sub_nouns(m.group(4), rng)
        if rng.random() < 0.5:
            a, b = b, a
        pl_verb = rng.choice(PLACE_VERBS)
        p_prep = rng.choice(IN_PREPS if prep == "in" else ON_PREPS)
        template = rng.choice([
            f"{pl_verb} both {a} and {b} {p_prep} {dest}",
            f"{pl_verb} {a} together with {b} {p_prep} {dest}",
            f"collect {a} and {b} and {pl_verb} them {p_prep} {dest}",
            f"move {a} and {b} {p_prep} {dest}",
        ])
        return _decorate(template, rng)

    # Pattern 3: "<CLAUSE1> and close it"
    m = re.fullmatch(r"(.+) and close it", t)
    if m:
        left_p = _paraphrase_simple_clause(m.group(1), rng)
        cl = rng.choice(CLOSE_VERBS)
        template = rng.choice([
            f"{left_p} and {cl} it",
            f"{left_p}, then {cl} it",
            f"first {left_p}, and then {cl} it",
        ])
        return _decorate(template, rng)

    # Pattern 4: Two action clauses joined by " and (put|place|open|push|turn) "
    m = re.fullmatch(r"(.+?) and ((?:put|place|open|push|turn) .+)", t)
    if m:
        left_p = _paraphrase_simple_clause(m.group(1), rng)
        right_p = _paraphrase_simple_clause(m.group(2), rng)
        conj = rng.choice([" and ", ", then ", " and then "])
        return _decorate(f"{left_p}{conj}{right_p}", rng)

    return _decorate(_paraphrase_simple_clause(t, rng), rng)


def _paraphrase_simple_clause(clause: str, rng: random.Random) -> str:
    c = _sub_nouns(clause, rng)
    is_turn_on = False
    if c.startswith("turn on "):
        c = rng.choice(TURN_ON_VERBS) + c[7:]
        is_turn_on = True
    elif c.startswith("put "):
        c = rng.choice(PLACE_VERBS) + c[3:]
    elif c.startswith("open "):
        c = rng.choice(OPEN_VERBS) + c[4:]
    elif c.startswith("push "):
        c = rng.choice(PUSH_VERBS) + c[4:]

    c = re.sub(r"\bin the\b", lambda _: f"{rng.choice(IN_PREPS)} the", c, count=1)
    if not is_turn_on:
        c = re.sub(r"\bon the\b", lambda _: f"{rng.choice(ON_PREPS)} the", c, count=1)
    c = re.sub(r"\bnext to\b", lambda _: rng.choice(NEXT_TO_PREPS), c, count=1)
    return c


def _decorate(text: str, rng: random.Random) -> str:
    out = f"{rng.choice(PREFIXES)}{text}{rng.choice(SUFFIXES)}".strip()
    if rng.random() < 0.35 and out:
        out = out[0].upper() + out[1:]
    return out
