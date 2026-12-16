from __future__ import annotations

import random
import re
import zlib
from collections import Counter, defaultdict
from dataclasses import dataclass

INTENTS = ("set_timer", "get_time", "set_reminder", "chitchat", "persona_switch", "statement", "question")
SPLITS = ("train", "val", "test")
PAD, UNK = "<pad>", "<unk>"
MIN_INTERRUPT_WORDS = 3

CONTRACTIONS = {
    "can't": "can not", "cannot": "can not", "won't": "will not", "don't": "do not", "doesn't": "does not",
    "isn't": "is not", "aren't": "are not", "wasn't": "was not", "weren't": "were not", "didn't": "did not",
    "it's": "it is", "that's": "that is", "what's": "what is", "i'm": "i am", "you're": "you are",
    "let's": "let us", "there's": "there is", "o'clock": "oclock",
}
_WORD = re.compile(r"[a-z]+|\d+")


def tokenize(text: str) -> list[str]:
    """Lowercase words; contractions are expanded so "isn't" and "is not" look identical; numbers become <num>."""
    text = text.lower().replace("’", "'")
    for short, long in CONTRACTIONS.items():
        text = re.sub(rf"\b{re.escape(short)}\b", long, text)
    return ["<num>" if token.isdigit() else token for token in _WORD.findall(text)]


@dataclass
class Vocabulary:
    tokens: list[str]

    def __post_init__(self):
        self.index = {token: i for i, token in enumerate(self.tokens)}

    @classmethod
    def build(cls, texts: list[str], min_count: int = 1) -> Vocabulary:
        counts = Counter(token for text in texts for token in tokenize(text))
        return cls([PAD, UNK] + sorted(t for t, n in counts.items() if n >= min_count))

    @property
    def pad_id(self) -> int:
        return self.index[PAD]

    @property
    def unk_id(self) -> int:
        return self.index[UNK]

    def encode(self, text: str) -> list[int]:
        return [self.index.get(token, self.unk_id) for token in tokenize(text)]

    def __len__(self) -> int:
        return len(self.tokens)


@dataclass(frozen=True)
class Example:
    text: str
    intent: int
    interrupt: int
    kind: str
    split: str
    fact: str = ""


@dataclass(frozen=True)
class Relation:
    plain: str
    negated: str
    question: str
    hypothetical: str


RELATIONS = {
    "orbits": Relation("{s} revolves around {o}", "{s} does not revolve around {o}",
                       "does {s} revolve around {o}", "{s} revolved around {o}"),
    "rises_in": Relation("{s} rises in {o}", "{s} does not rise in {o}", "does {s} rise in {o}", "{s} rose in {o}"),
    "is": Relation("{s} is {o}", "{s} is not {o}", "is {s} {o}", "{s} were {o}"),
    "made_of": Relation("{s} is made of {o}", "{s} is not made of {o}", "is {s} made of {o}", "{s} were made of {o}"),
    "can": Relation("{s} can {o}", "{s} can not {o}", "can {s} {o}", "{s} could {o}"),
    "boils_at": Relation("{s} boils at {o}", "{s} does not boil at {o}", "does {s} boil at {o}", "{s} boiled at {o}"),
    "freezes_at": Relation("{s} freezes at {o}", "{s} does not freeze at {o}", "does {s} freeze at {o}",
                           "{s} froze at {o}"),
    "capital": Relation("the capital of {s} is {o}", "the capital of {s} is not {o}",
                        "is the capital of {s} {o}", "the capital of {s} were {o}"),
    "has": Relation("{s} has {o}", "{s} does not have {o}", "does {s} have {o}", "{s} had {o}"),
    "live_in": Relation("{s} live in {o}", "{s} do not live in {o}", "do {s} live in {o}", "{s} lived in {o}"),
    "eat": Relation("{s} eat {o}", "{s} do not eat {o}", "do {s} eat {o}", "{s} ate {o}"),
    "tastes": Relation("{s} tastes {o}", "{s} does not taste {o}", "does {s} taste {o}", "{s} tasted {o}"),
    "jealous": Relation("{s} is jealous of {o}", "{s} is not jealous of {o}", "is {s} jealous of {o}",
                        "{s} were jealous of {o}"),
}


@dataclass(frozen=True)
class Fact:
    """One subject + relation, with the objects that make it true and the ones that make it false (or absurd)."""

    relation: str
    subject: str
    true: tuple[str, ...]
    false: tuple[str, ...]
    absurd: bool = False


def _facts(relation: str, rows: list[tuple], absurd: bool = False) -> list[Fact]:
    return [Fact(relation, subject, tuple(true), tuple(false), absurd) for subject, true, false in rows]


FACTS = [
    *_facts("orbits", [
        ("the earth", ["the sun"], ["the moon", "mars"]),
        ("the moon", ["the earth"], ["mars", "jupiter"]),
        ("the sun", [], ["the earth", "the moon"]),
        ("mars", ["the sun"], ["the moon", "the earth"]),
    ]),
    *_facts("rises_in", [("the sun", ["the east"], ["the west", "the north"])]),
    *_facts("is", [
        ("the sun", ["a star", "hot"], ["a planet", "cold"]),
        ("the moon", ["smaller than the earth"], ["bigger than the earth", "a star"]),
        ("the sky", ["blue"], ["green", "purple"]),
        ("grass", ["green"], ["purple", "blue"]),
        ("snow", ["white", "cold"], ["black", "hot"]),
        ("fire", ["hot"], ["cold", "wet"]),
        ("ice", ["cold"], ["hot"]),
        ("a whale", ["a mammal"], ["a fish", "an insect"]),
        ("a spider", ["an arachnid"], ["an insect", "a mammal"]),
        ("a tomato", ["a fruit"], ["a planet", "a mammal"]),
        ("mount everest", ["in asia", "the tallest mountain"], ["in africa", "a lake"]),
        ("the pacific", ["an ocean"], ["a desert", "a mountain"]),
    ]),
    *_facts("made_of", [
        ("the moon", ["rock"], ["cheese"]),
        ("glass", ["sand"], ["ice", "cheese"]),
        ("ice", ["water"], ["glass", "sugar"]),
        ("bread", ["flour"], ["metal", "rocks"]),
    ]),
    *_facts("can", [
        ("fish", ["swim"], ["climb trees", "talk"]),
        ("birds", ["fly"], ["read", "breathe underwater"]),
        ("dogs", ["bark", "swim"], ["fly", "talk"]),
        ("humans", ["walk", "talk"], ["breathe underwater", "fly"]),
        ("cars", ["carry people"], ["think", "swim"]),
    ]),
    *_facts("boils_at", [("water", ["one hundred degrees"], ["ten degrees", "zero degrees"])]),
    *_facts("freezes_at", [("water", ["zero degrees"], ["fifty degrees", "one hundred degrees"])]),
    *_facts("capital", [
        ("france", ["paris"], ["london", "berlin"]),
        ("japan", ["tokyo"], ["paris", "beijing"]),
        ("italy", ["rome"], ["madrid", "paris"]),
        ("egypt", ["cairo"], ["rome", "london"]),
        ("spain", ["madrid"], ["rome", "tokyo"]),
        ("germany", ["berlin"], ["vienna", "paris"]),
        ("england", ["london"], ["paris", "berlin"]),
        ("china", ["beijing"], ["tokyo", "cairo"]),
    ]),
    *_facts("has", [
        ("a triangle", ["three sides"], ["four sides", "five sides"]),
        ("a square", ["four sides"], ["three sides", "six sides"]),
        ("a spider", ["eight legs"], ["six legs", "two legs"]),
        ("a week", ["seven days"], ["ten days", "five days"]),
        ("a year", ["twelve months"], ["ten months", "twenty months"]),
        ("a dog", ["four legs"], ["eight legs", "wings"]),
    ]),
    *_facts("live_in", [
        ("penguins", ["antarctica"], ["the desert", "the arctic"]),
        ("polar bears", ["the arctic"], ["antarctica", "the desert"]),
        ("camels", ["the desert"], ["the ocean"]),
        ("sharks", ["the ocean"], ["trees", "the desert"]),
    ]),
    *_facts("eat", [
        ("cows", ["grass"], ["rocks", "cars"]),
        ("pandas", ["bamboo"], ["rocks", "cars"]),
    ]),
    *_facts("tastes", [
        ("sugar", ["sweet"], ["salty", "spicy"]),
        ("a lemon", ["sour"], ["sweet"]),
    ]),
    *_facts("is", [
        ("tuesday", ["a day of the week"], ["a vegetable", "jealous", "made of glass"]),
        ("my toaster", ["in the kitchen"], ["in love with the moon", "a famous singer"]),
    ], absurd=True),
    *_facts("can", [
        ("rocks", [], ["think", "sing", "dance"]),
        ("my toaster", ["make toast"], ["sing opera", "fall in love"]),
    ], absurd=True),
    *_facts("tastes", [("the number seven", [], ["loud", "purple"])], absurd=True),
    *_facts("jealous", [
        ("my dog", ["the cat"], []),
        ("my sister", ["my friend"], []),
        ("the refrigerator", [], ["my homework", "tuesday"]),
        ("my toaster", [], ["the moon", "the microwave"]),
    ], absurd=True),
]

CARRIERS = {
    "train": ["", "i think", "did you know that", "i heard that", "everyone knows", "my friend told me",
              "actually", "so basically", "listen"],
    "val": ["i read that", "fun fact"],
    "test": ["honestly", "i am pretty sure"],
}
NEGATION_FRAMES = ["{neg}", "it is not true that {plain}"]
HYPOTHETICAL_FRAMES = ["if {hyp} what would happen", "what if {hyp}", "imagine if {hyp}",
                       "what would happen if {hyp}", "suppose {plain}", "if {hyp} would we notice"]
QUESTION_FRAMES = ["{q}", "is it true that {plain}", "can you tell me if {plain}"]

DURATIONS = ["{n} minutes", "{n} seconds", "{n} hours", "one minute", "half an hour", "an hour", "ten minutes",
             "five minutes", "thirty seconds", "two hours", "a minute and a half"]
TASKS = ["call mom", "buy milk", "feed the cat", "take my pills", "water the plants", "finish my homework",
         "charge my phone", "email my professor", "pick up the laundry", "stretch", "drink water", "call the dentist"]
WHEN = ["", "tomorrow", "tonight", "in an hour", "at {n}", "at {n} pm", "on monday", "after lunch", "this evening",
        "in ten minutes"]
CITIES = ["london", "tokyo", "cairo", "new york", "paris", "dubai"]
MODES = ["radio", "normal", "alastor", "old timey", "nineteen twenties", "regular"]
POLITE = ["", "hey", "hey alastor", "please", "okay", "could you"]

COMMANDS = {
    "set_timer": ["set a timer for {d}", "start a timer for {d}", "start a {n} minute timer", "timer for {d}",
                  "count down {d}", "can you set a timer for {d}", "put a timer on for {d}", "time {d} for me"],
    "get_time": ["what time is it", "what is the time", "tell me the time", "do you know what time it is",
                 "what time is it in {city}", "what is the time in {city}", "can you check the time",
                 "how late is it", "what is the current time", "is it past {n} yet"],
    "set_reminder": ["remind me to {task} {when}", "set a reminder to {task} {when}", "can you remind me to {task}",
                     "do not let me forget to {task} {when}", "remind me {when} to {task}",
                     "make a reminder to {task} {when}"],
    "chitchat": ["how are you", "tell me a joke", "who are you", "good morning", "good night", "thank you",
                 "what is your name", "you are funny", "i am bored", "do you like music", "how was your day",
                 "sing me a song", "that was hilarious", "hello there", "what do you think about jazz",
                 "i had a long day", "you sound wonderful", "what is your favorite song"],
    "persona_switch": ["switch to {mode} mode", "talk like alastor", "go back to your normal voice",
                       "turn on the radio voice", "turn off the radio voice", "enable {mode} mode",
                       "change your voice to {mode}", "be alastor again", "stop the radio effect",
                       "use your {mode} voice", "drop the act and talk normally", "put the radio filter back on"],
}


def _bucket(key: str, buckets: int = 10) -> int:
    return zlib.crc32(key.encode()) % buckets


def _fact_split(fact: Fact) -> str:
    """Negated, hypothetical and question forms of 40% of facts are held out, to test composition."""
    bucket = _bucket(f"{fact.relation}|{fact.subject}")
    return "train" if bucket < 6 else "val" if bucket < 8 else "test"


def normalize(text: str) -> str:
    return " ".join(tokenize(text))


def _statement_examples() -> list[Example]:
    statement, question = INTENTS.index("statement"), INTENTS.index("question")
    examples = []
    for fact in FACTS:
        relation = RELATIONS[fact.relation]
        compositional_split = _fact_split(fact)
        objects = [(o, 0) for o in fact.true] + [(o, 1) for o in fact.false]
        for obj, wrong in objects:
            forms = {name: getattr(relation, name).format(s=fact.subject, o=obj)
                     for name in ("plain", "negated", "question", "hypothetical")}
            key = f"{fact.relation}|{fact.subject}|{obj}"
            kind = ("absurd" if fact.absurd else "false") if wrong else "true"
            for split, carriers in CARRIERS.items():
                for carrier in carriers:
                    examples.append(Example(normalize(f"{carrier} {forms['plain']}"), statement, wrong, kind, split,
                                            f"{key}|plain"))
            for frame in NEGATION_FRAMES:
                text = normalize(frame.format(neg=forms["negated"], plain=forms["plain"]))
                examples.append(Example(text, statement, 1 - wrong, "negated", compositional_split, f"{key}|negated"))
            for frame in HYPOTHETICAL_FRAMES:
                text = normalize(frame.format(hyp=forms["hypothetical"], plain=forms["plain"]))
                examples.append(Example(text, question if "what" in frame else statement, 0, "hypothetical",
                                        compositional_split, f"{key}|hypothetical"))
            for frame in QUESTION_FRAMES:
                text = normalize(frame.format(q=forms["question"], plain=forms["plain"]))
                examples.append(Example(text, question, 0, "question", compositional_split, f"{key}|question"))
    return examples


def _fill(template: str, rng: random.Random) -> str:
    values = {"n": str(rng.choice([2, 3, 5, 7, 10, 15, 20, 25, 30, 45, 90])), "city": rng.choice(CITIES),
              "task": rng.choice(TASKS), "mode": rng.choice(MODES)}
    values["d"] = rng.choice(DURATIONS).format(**values)
    values["when"] = rng.choice(WHEN).format(**values)
    return template.format(**values)


def _command_examples(rng: random.Random, per_template: int = 60) -> list[Example]:
    examples = []
    for intent, templates in COMMANDS.items():
        for template in templates:
            for _ in range(per_template):
                text = normalize(f"{rng.choice(POLITE)} {_fill(template, rng)}")
                bucket = _bucket(text)
                split = "train" if bucket < 6 else "val" if bucket < 8 else "test"
                examples.append(Example(text, INTENTS.index(intent), 0, "command", split))
    return examples


def _dedupe(examples: list[Example]) -> list[Example]:
    """One copy of each token sequence, in the earliest split it was generated for (train > val > test).

    Texts are already normalized, so "at 5 pm" and "at 7 pm" (both "at <num> pm") count as one sentence.
    """
    best: dict[str, Example] = {}
    for example in examples:
        current = best.get(example.text)
        if current is None or SPLITS.index(example.split) < SPLITS.index(current.split):
            best[example.text] = example
    return list(best.values())


def _prefix_examples(sentences: list[Example]) -> list[Example]:
    """Every proper prefix of every sentence, labelled from the whole generated world.

    A prefix is an interruption only once every sentence that continues it is false or absurd: "the sun
    revolves around the" can only end badly, but "the earth revolves around the" might still end in "sun".
    """
    endings: dict[tuple[str, ...], list[Example]] = defaultdict(list)
    for sentence in sentences:
        tokens = tuple(tokenize(sentence.text))
        for n in range(1, len(tokens) + 1):
            endings[tokens[:n]].append(sentence)
    full = {tuple(tokenize(s.text)) for s in sentences}
    prefixes = []
    for tokens, continuations in endings.items():
        if tokens in full:
            continue
        interrupt = int(len(tokens) >= MIN_INTERRUPT_WORDS and all(s.interrupt for s in continuations))
        intent = Counter(s.intent for s in continuations).most_common(1)[0][0]
        split = min((s.split for s in continuations), key=SPLITS.index)
        facts = {"|".join(s.fact.split("|")[:2]) for s in continuations}
        fact = f"{facts.pop()}||prefix" if len(facts) == 1 and "" not in facts else ""
        prefixes.append(Example(" ".join(tokens), intent, interrupt, "prefix", split, fact))
    return prefixes


def _balance(examples: list[Example], rng: random.Random) -> list[Example]:
    """Oversamples every intent up to the size of the largest one (training split only)."""
    by_intent = defaultdict(list)
    for example in examples:
        by_intent[example.intent].append(example)
    target = max(len(group) for group in by_intent.values())
    balanced = []
    for group in by_intent.values():
        balanced += group + [rng.choice(group) for _ in range(target - len(group))]
    rng.shuffle(balanced)
    return balanced


def build_dataset(seed: int = 0) -> dict[str, list[Example]]:
    rng = random.Random(seed)
    sentences = _dedupe(_statement_examples() + _command_examples(rng))
    prefixes = _prefix_examples(sentences)
    splits = {name: [e for e in sentences if e.split == name] for name in SPLITS}
    splits["train"] = _balance(splits["train"], rng)
    for name in SPLITS:
        splits[name] += [p for p in prefixes if p.split == name]
    return splits


def training_texts(seed: int = 0) -> set[str]:
    return {e.text for e in build_dataset(seed)["train"]}
