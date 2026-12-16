from __future__ import annotations

import random
import re
import zlib
from dataclasses import dataclass

from .nlp_data import (CITIES, CONTRACTIONS, DURATIONS, FACTS, INTENTS, POLITE, RELATIONS, TASKS, WHEN, Example,
                       build_dataset)

MODES = ("normal", "alastor")
TONES = ("calm", "energetic", "urgent")
INTENT_TAGS = ("set_timer", "get_time", "set_reminder", "chitchat", "persona_switch", "statement", "question", "none")
PAD, UNK, BOS, EOS = "<pad>", "<unk>", "<bos>", "<eos>"
SPECIALS = [PAD, UNK, BOS, EOS, "<interrupted>", "<time>",
            *(f"<{m}>" for m in MODES), *(f"<tone_{t}>" for t in TONES), *(f"<intent_{i}>" for i in INTENT_TAGS)]
ALASTOR_MARKERS = {"dear", "darling", "ha", "naaa"}
INTENT_DROPOUT = 0.1

_TOKEN = re.compile(r"<[a-z_]+>|[a-z]+|\d+|[.,!?:]")


def tokenize(text: str) -> list[str]:
    """Like Milestone 4's tokenizer, but keeps numbers and punctuation: replies need to say "5 minutes."."""
    text = text.lower().replace("’", "'")
    for short, long in CONTRACTIONS.items():
        text = re.sub(rf"\b{re.escape(short)}\b", long, text)
    return _TOKEN.findall(text)


def detokenize(tokens: list[str], time_text: str | None = None) -> str:
    text = re.sub(r" ([.,!?:])", r"\1", " ".join(tokens))
    if time_text:
        text = text.replace("<time>", time_text)
    text = re.sub(r"(^|[.!?] )([a-z])", lambda m: m.group(1) + m.group(2).upper(), text)
    return re.sub(r"\bi\b", "I", text)


def is_alastor_style(tokens: list[str]) -> bool:
    return bool(ALASTOR_MARKERS & set(tokens))


@dataclass
class Vocab:
    tokens: list[str]

    def __post_init__(self):
        self.index = {t: i for i, t in enumerate(self.tokens)}

    @classmethod
    def build(cls, token_lists: list[list[str]]) -> Vocab:
        seen = sorted({t for tokens in token_lists for t in tokens} - set(SPECIALS))
        return cls(SPECIALS + seen)

    def encode(self, tokens: list[str]) -> list[int]:
        return [self.index.get(t, self.index[UNK]) for t in tokens]

    def decode(self, ids: list[int]) -> list[str]:
        return [self.tokens[i] for i in ids]

    def id(self, token: str) -> int:
        return self.index[token]

    def __len__(self) -> int:
        return len(self.tokens)


def source_tokens(mode: str, tone: str, intent: str, utterance: str, interrupted: bool = False) -> list[str]:
    """Everything the decoder is conditioned on: [<mode>, <tone_x>, <intent_y>, (<interrupted>), words...]."""
    tags = [f"<{mode}>", f"<tone_{tone}>", f"<intent_{intent}>"] + (["<interrupted>"] if interrupted else [])
    return tags + tokenize(utterance)


REPLIES = {
    "agree": {"normal": ["that is right, {claim}.", "correct, {claim}."],
              "alastor": ["quite right, my dear, {claim}. how refreshingly sane!",
                          "correct, darling! {claim}. i am almost disappointed."]},
    "correct": {"normal": ["actually, {fix}.", "i do not think so. {fix}."],
                "alastor": ["ha ha ha! oh, my dear, {fix}.", "how delightfully wrong, darling! {fix}."]},
    "interrupt": {"normal": ["sorry to cut in, but {fix}.", "wait, {fix}."],
                  "alastor": ["na na naaa! hold your tongue, my dear. {fix}.", "na na naaa! tsk tsk, darling. {fix}."]},
    "yes": {"normal": ["yes, {claim}."], "alastor": ["why yes, my dear, {claim}."]},
    "no": {"normal": ["no, {fix}."], "alastor": ["ha ha! no, darling, {fix}."]},
    "hypothetical": {"normal": ["that is a fun thought experiment.", "interesting hypothetical!"],
                     "alastor": ["ah, a hypothetical! imagination is the finest broadcast, darling.",
                                 "what a delicious idea, my dear. pure fiction, of course."]},
    "set_timer": {"normal": ["timer set for {d}.", "starting a timer for {d}."],
                  "alastor": ["tick tock, darling! {d} on the clock.", "{d} it is, my dear. do not be late!"]},
    "get_time": {"normal": ["it is <time>.", "right now it is <time>."],
                 "alastor": ["the clock strikes <time>, my dear!",
                             "it is <time>, darling. time flies when you are being entertained!"]},
    "get_time_city": {"normal": ["it is <time> here. i can not check the time in {city} yet."],
                      "alastor": ["it is <time> here, my dear. {city} is beyond my broadcast range!"]},
    "set_reminder": {"normal": ["okay, i will remind you to {task}{when}.", "reminder saved: {task}{when}."],
                     "alastor": ["consider it done, darling. i will remind you to {task}{when}.",
                                 "ha ha! i never forget, my dear. {task}{when}, noted."]},
    "to_alastor": {"normal": ["switching to alastor mode."],
                   "alastor": ["ha ha! you rang? the radio demon is on the air, my dear!"]},
    "to_normal": {"normal": ["okay, back to my normal voice."],
                  "alastor": ["very well, darling. i shall tone it down, for now."]},
}

CHITCHAT = {
    "how are you": (["i am doing well, thanks for asking.", "pretty good! how are you?"],
                    ["simply marvelous, my dear! and you?", "never better, darling. the static is lovely today."]),
    "tell me a joke": (["why did the scarecrow win an award? because he was outstanding in his field."],
                       ["ha ha! a joke, my dear? your last sentence was one!",
                        "why did the radio blush, darling? it saw the antenna dancing."]),
    "who are you": (["i am your voice assistant."], ["i am alastor, the radio demon, my dear! at your service."]),
    "good morning": (["good morning! how can i help?"], ["good morning, darling! the broadcast never sleeps."]),
    "good night": (["good night, sleep well."], ["good night, my dear. do not let the static bite."]),
    "thank you": (["you are welcome!", "happy to help."], ["my pleasure, darling. remember, a deal is a deal!"]),
    "what is your name": (["i am your assistant. i do not have a name yet."], ["the name is alastor, my dear!"]),
    "you are funny": (["thanks, i try!"], ["ha ha! naturally, darling. i am a professional."]),
    "i am bored": (["want me to tell you a joke?"], ["bored? my dear, let me put on a show!"]),
    "do you like music": (["i do! what kind of music do you like?"],
                          ["jazz, my dear! nothing beats a nineteen twenties swing."]),
    "how was your day": (["pretty good, thanks for asking!"], ["delightfully chaotic, darling!"]),
    "sing me a song": (["i am not much of a singer, but la la la!"], ["ha ha! la di da, my dear, the show must go on!"]),
    "that was hilarious": (["glad you liked it!"], ["of course it was, darling!"]),
    "hello there": (["hello! how can i help?"], ["well hello, my dear! you are on the air!"]),
    "what do you think about jazz": (["jazz is great!"], ["jazz is the finest music ever broadcast, darling!"]),
    "i had a long day": (["sorry to hear that. want to talk about it?"],
                         ["oh, my dear, smile! you are never fully dressed without one."]),
    "you sound wonderful": (["thank you!"], ["ha ha! the radio does wonders, darling."]),
    "what is your favorite song": (["i like whatever you like."], ["anything with a trumpet, my dear!"]),
    "what can you do": (["i can set timers, tell the time, set reminders and chat."],
                        ["timers, reminders, the time, and correcting you, my dear!"]),
    "are you evil": (["no, i am just here to help."],
                     ["ha ha! evil is such a strong word, darling. i prefer entertaining."]),
    "are you a robot": (["i am a voice assistant. soon i will live inside a little robot."],
                        ["a robot? my dear, i am a radio demon in a tin can!"]),
    "who made you": (["i was built by my author as a university project."],
                     ["a clever student, my dear. i simply made myself at home."]),
}

TONE_LEADS = {
    "normal": {"calm": [""], "energetic": ["sure thing!"], "urgent": ["right away."]},
    "alastor": {"calm": [""], "energetic": ["such enthusiasm!"], "urgent": ["temper, temper!"]},
}
NORMAL_TONE_INTENTS = {"set_timer", "get_time", "set_reminder", "persona_switch"}

CORRECTION_OVERRIDES = {
    ("orbits", "the sun"): ["the earth revolves around the sun"],
    ("can", "rocks"): ["rocks can not do anything, they are rocks"],
    ("tastes", "the number seven"): ["numbers do not have a taste"],
    ("jealous", "the refrigerator"): ["refrigerators do not have feelings"],
    ("jealous", "my toaster"): ["toasters do not have feelings"],
    ("is", "my toaster"): ["a toaster is just a kitchen appliance"],
    ("can", "my toaster"): ["toasters can only make toast"],
}
FACT_INDEX = {(f.relation, f.subject): f for f in FACTS}

TIMER_TEMPLATES = ["set a timer for {d}", "start a timer for {d}", "timer for {d}", "count down {d}",
                   "can you set a timer for {d}", "put a timer on for {d}", "time {d} for me"]
TIME_TEMPLATES = ["what time is it", "what is the time", "tell me the time", "do you know what time it is",
                  "can you check the time", "how late is it", "what is the current time"]
TIME_CITY_TEMPLATES = ["what time is it in {city}", "what is the time in {city}"]
REMINDER_TEMPLATES = ["remind me to {task}{when}", "set a reminder to {task}{when}",
                      "do not let me forget to {task}{when}", "make a reminder to {task}{when}"]
PERSONA_FIXED = {"talk like alastor": "alastor", "turn on the radio voice": "alastor", "be alastor again": "alastor",
                 "put the radio filter back on": "alastor", "go back to your normal voice": "normal",
                 "turn off the radio voice": "normal", "stop the radio effect": "normal",
                 "drop the act and talk normally": "normal"}
PERSONA_SLOTTED = ["switch to {mode} mode", "enable {mode} mode", "change your voice to {mode}", "use your {mode} voice"]
PERSONA_VALUES = {"radio": "alastor", "alastor": "alastor", "old timey": "alastor", "nineteen twenties": "alastor",
                  "normal": "normal", "regular": "normal"}
NUMBERS = list(range(1, 61)) + [75, 90, 120]


@dataclass(frozen=True)
class Turn:
    """One user turn with every acceptable reply; training samples one, evaluation accepts any."""

    utterance: str
    intent: str
    category: str
    split: str
    slots: tuple[tuple[str, str], ...] = ()
    fixes: tuple[str, ...] = ()
    interrupted: bool = False

    def replies(self, mode: str, tone: str) -> list[str]:
        slots = dict(self.slots)
        if self.category == "chitchat":
            bodies = CHITCHAT[slots["base"]][MODES.index(mode)]
        else:
            templates = REPLIES[self.category][mode]
            bodies = [t.format(**slots, fix=fix) for t in templates for fix in (self.fixes or ("",))]
        leads = [""] if self.interrupted else TONE_LEADS[mode][tone]
        if mode == "normal" and self.intent not in NORMAL_TONE_INTENTS:
            leads = [""]
        return [" ".join(f"{lead} {body}".split()) for lead in leads for body in bodies]


def _plain(relation: str, subject: str, obj: str) -> str:
    return RELATIONS[relation].plain.format(s=subject, o=obj)


def corrections(relation: str, subject: str) -> tuple[str, ...]:
    fact = FACT_INDEX[(relation, subject)]
    return tuple(CORRECTION_OVERRIDES.get((relation, subject)) or [_plain(relation, subject, t) for t in fact.true])


def _statement_turn(example: Example) -> Turn | None:
    if not example.fact:
        return None
    relation, subject, obj, form = example.fact.split("|")
    intent = INTENTS[example.intent]
    fact = FACT_INDEX[(relation, subject)]
    is_true = obj in fact.true
    if form == "prefix":
        return Turn(example.text, intent, "interrupt", example.split, fixes=corrections(relation, subject),
                    interrupted=True) if example.interrupt else None
    if form == "hypothetical":
        return Turn(example.text, intent, "hypothetical", example.split)
    if form == "question":
        if is_true:
            return Turn(example.text, intent, "yes", example.split, (("claim", _plain(relation, subject, obj)),))
        return Turn(example.text, intent, "no", example.split, fixes=corrections(relation, subject))
    if form == "negated":
        if is_true:
            return Turn(example.text, intent, "correct", example.split, fixes=(_plain(relation, subject, obj),))
        claim = RELATIONS[relation].negated.format(s=subject, o=obj)
        return Turn(example.text, intent, "agree", example.split, (("claim", claim),))
    if is_true:
        return Turn(example.text, intent, "agree", example.split, (("claim", _plain(relation, subject, obj)),))
    return Turn(example.text, intent, "correct", example.split, fixes=corrections(relation, subject))


def _split_of(text: str) -> str:
    bucket = zlib.crc32(" ".join(tokenize(text)).encode()) % 20
    return "train" if bucket < 14 else "val" if bucket < 17 else "test"


def _command_turns(rng: random.Random, rounds: int = 400) -> list[Turn]:
    turns = []

    def add(text: str, intent: str, category: str, **slots: str) -> None:
        text = " ".join(f"{rng.choice(POLITE)} {text}".split())
        turns.append(Turn(text, intent, category, _split_of(text), tuple(slots.items())))

    for _ in range(rounds):
        n = rng.choice(NUMBERS)
        duration = rng.choice(DURATIONS).format(n=n)
        add(rng.choice(TIMER_TEMPLATES).format(d=duration), "set_timer", "set_timer", d=duration)
        add(rng.choice(TIME_TEMPLATES), "get_time", "get_time")
        city = rng.choice(CITIES)
        add(rng.choice(TIME_CITY_TEMPLATES).format(city=city), "get_time", "get_time_city", city=city)
        task, when = rng.choice(TASKS), rng.choice(WHEN).format(n=rng.choice(NUMBERS))
        when = f" {when}" if when else ""
        add(rng.choice(REMINDER_TEMPLATES).format(task=task, when=when), "set_reminder", "set_reminder",
            task=task, when=when)
        phrase, target = rng.choice(list(PERSONA_FIXED.items()))
        add(phrase, "persona_switch", f"to_{target}")
        value = rng.choice(list(PERSONA_VALUES))
        add(rng.choice(PERSONA_SLOTTED).format(mode=value), "persona_switch", f"to_{PERSONA_VALUES[value]}")
    for base in CHITCHAT:
        for polite in POLITE:
            text = f"{polite} {base}".strip()
            turns.append(Turn(text, "chitchat", "chitchat", _split_of(text), (("base", base),)))
    return turns


def build_turns(seed: int = 0) -> dict[str, list[Turn]]:
    rng = random.Random(seed)
    examples = {e.text: e for split in build_dataset(seed).values() for e in split if e.fact}
    turns = [t for t in map(_statement_turn, examples.values()) if t] + _command_turns(rng)
    unique = {}
    for turn in turns:
        unique.setdefault((turn.utterance, turn.interrupted), turn)
    return {split: [t for t in unique.values() if t.split == split] for split in ("train", "val", "test")}


@dataclass(frozen=True)
class Pair:
    source: list[str]
    target: list[str]
    turn: Turn
    mode: str
    tone: str


def oversample(turns: list[Turn], rng: random.Random, minimum: int = 250) -> list[Turn]:
    """Repeats turns of small categories (each repeat gets a freshly sampled reply) up to `minimum` per category."""
    by_category: dict[str, list[Turn]] = {}
    for turn in turns:
        by_category.setdefault(turn.category, []).append(turn)
    result = []
    for group in by_category.values():
        result += group + [rng.choice(group) for _ in range(max(0, minimum - len(group)))]
    return result


def make_pairs(turns: list[Turn], rng: random.Random, intent_dropout: float = 0.0) -> list[Pair]:
    """Each turn in both modes; every tone for commands and chitchat (tone changes those replies), one otherwise."""
    pairs = []
    for turn in turns:
        tones = TONES if turn.intent in NORMAL_TONE_INTENTS | {"chitchat"} else (rng.choice(TONES),)
        for mode in MODES:
            for tone in tones:
                intent = "none" if rng.random() < intent_dropout else turn.intent
                source = source_tokens(mode, tone, intent, turn.utterance, turn.interrupted)
                target = tokenize(rng.choice(turn.replies(mode, tone)))
                pairs.append(Pair(source, target, turn, mode, tone))
    return pairs
