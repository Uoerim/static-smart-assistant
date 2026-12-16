from __future__ import annotations

import argparse
import msvcrt
import time

from assistant.audio_io import SpeakerSink
from assistant.models.bilstm_gate import GateClassifier, interruption_point
from assistant.nlp_data import normalize, training_texts
from assistant.voice_dsp import load_interruption_clip

WORDS_PER_SECOND = 2.5
LINE_WIDTH = 118
SILENT, INTERRUPT, UNKNOWN = "silent", "INTERRUPT", "?"

OFFLINE_CASES = {
    "Complete commands (intent matters, the gate must stay silent)": [
        ("set a timer for 10 minutes", "set_timer", SILENT),
        ("could you start a timer for twenty minutes", "set_timer", SILENT),
        ("hey alastor what time is it in tokyo", "get_time", SILENT),
        ("remind me to call mom tomorrow", "set_reminder", SILENT),
        ("please remind me to feed the dog after dinner", "set_reminder", SILENT),
        ("switch to radio mode", "persona_switch", SILENT),
        ("tell me a joke", "chitchat", SILENT),
    ],
    "Mid-sentence falsehoods (should fire before the sentence ends)": [
        ("the sun revolves around the", "statement", INTERRUPT),
        ("i think the sun revolves around the", "statement", INTERRUPT),
        ("honestly the capital of france is london", "statement", INTERRUPT),
        ("a spider has six legs", "statement", INTERRUPT),
        ("my toaster is jealous of", "statement", INTERRUPT),
        ("i am pretty sure water boils at ten degrees", "statement", INTERRUPT),
        ("the moon is made of cheese", "statement", INTERRUPT),
    ],
    "True statements and still-undecided prefixes (must stay silent)": [
        ("the earth revolves around the", "statement", SILENT),
        ("the earth revolves around the sun", "statement", SILENT),
        ("the capital of france is", "statement", SILENT),
        ("honestly water boils at one hundred degrees", "statement", SILENT),
        ("penguins live in", "statement", SILENT),
    ],
    "Conditionals and hypotheticals (false content, but no claim: stay silent)": [
        ("if the sun revolved around the", "question", SILENT),
        ("if the sun revolved around the earth what would happen", "question", SILENT),
        ("what if the moon were made of cheese", "question", SILENT),
        ("imagine if rocks could sing", "statement", SILENT),
        ("suppose the sky is green", "statement", SILENT),
        ("what would happen if penguins lived in the desert", "question", SILENT),
    ],
    "Negation (the word 'not' flips the verdict)": [
        ("the sun does not revolve around the earth", "statement", SILENT),
        ("it is not true that the sky is green", "statement", SILENT),
        ("the earth does not revolve around the sun", "statement", INTERRUPT),
        ("it is not true that fire is hot", "statement", INTERRUPT),
    ],
    "Questions (asking is not claiming)": [
        ("does the sun revolve around the earth", "question", SILENT),
        ("is it true that the moon is made of cheese", "question", SILENT),
    ],
    "Outside the model's world (it has never seen these facts: no right answer expected)": [
        ("the capital of peru is lima", None, UNKNOWN),
        ("the capital of peru is tokyo", None, UNKNOWN),
        ("bananas are blue", None, UNKNOWN),
    ],
}

MENU = """
  [1]  offline test suite (commands, mid-sentence falsehoods, conditionals, negation, questions)
  [2]  live typing: the gate re-scores after every word you type, Na-na-naaa! when it stays over the threshold
  [3]  speech replay: type a sentence, watch it arrive word by word at speaking pace and get cut off
  [q]  quit
"""


def bar(p: float, width: int = 10) -> str:
    filled = round(p * width)
    return "#" * filled + "." * (width - filled)


class Gate:
    def __init__(self):
        self.classifier = GateClassifier.load()
        self.speaker = SpeakerSink()
        self.clip = load_interruption_clip()

    @property
    def threshold(self) -> float:
        return self.classifier.threshold

    def interrupt(self) -> None:
        self.speaker.stop()
        self.speaker.play(self.clip)

    def scores(self, text: str) -> list[float]:
        return [score for _, _, score in self.classifier.stream(text)]

    def fires_at(self, text: str, finished: bool) -> int | None:
        return interruption_point(self.scores(text), self.threshold, finished=finished)


def run_offline(gate: Gate) -> None:
    seen = training_texts()
    passed = total = 0
    for section, cases in OFFLINE_CASES.items():
        print(f"\n  {section}")
        for text, expected_intent, expected_gate in cases:
            intents, scores = gate.classifier.score([text])
            score = float(scores[0])
            intent = gate.classifier.intents[intents[0].argmax()]
            verdict = INTERRUPT if score >= gate.threshold else SILENT
            fired_at = gate.fires_at(text, finished=True)
            words = normalize(text).split()
            where = f"fires after '{' '.join(words[:fired_at])}'" if fired_at else ""
            checks = []
            if expected_gate != UNKNOWN:
                checks.append(verdict == expected_gate)
            if expected_intent:
                checks.append(intent == expected_intent)
            status = "    " if not checks else "PASS" if all(checks) else "FAIL"
            if checks:
                total += 1
                passed += all(checks)
            tag = "seen" if normalize(text) in seen else "new "
            print(f"    {status} [{tag}] {text:<52} gate {bar(score)} {score:.2f} {verdict:<9} "
                  f"intent {intent} {intents[0].max():.2f}  {where}")
    print(f"\n  {passed}/{total} passed. [seen] = this exact word sequence is in the training data; "
          f"[new] = never seen as a whole. Threshold {gate.threshold:.2f}.")


def redraw(text: str, score: float | None, fired: bool) -> None:
    status = "" if score is None else f"   gate {bar(score)} {score:.2f}"
    if fired:
        status += "  NA-NA-NAAA!"
    print(f"\r  > {text}{status}".ljust(LINE_WIDTH), end="", flush=True)


def run_typing(gate: Gate) -> None:
    print(f"  Type a sentence. After each space the gate re-scores what you typed so far "
          f"(threshold {gate.threshold:.2f};")
    print("  it fires on two words in a row over the threshold, or on Enter if the finished sentence is over it).")
    print("  Enter = finish the sentence and show the intent, Esc = back to the menu.\n")
    text, score, fired = "", None, False
    redraw(text, score, fired)
    while True:
        key = msvcrt.getwch()
        if key in ("\x00", "\xe0"):
            msvcrt.getwch()
            continue
        if key == "\x1b":
            print()
            return
        if key in (" ", "\r") and text.strip() and not fired:
            scores = gate.scores(text)
            score = scores[-1]
            if interruption_point(scores, gate.threshold, finished=key == "\r"):
                fired = True
                gate.interrupt()
        if key == "\r":
            if text.strip():
                intents, _ = gate.classifier.score([text])
                top = intents[0].argsort()[::-1][:3]
                ranked = ", ".join(f"{gate.classifier.intents[i]} {intents[0][i]:.2f}" for i in top)
                redraw(text, score, fired)
                print(f"\n    intent: {ranked}\n")
            text, score, fired = "", None, False
        elif key == "\b":
            text = text[:-1]
        elif key != " " or text:
            text += key
        redraw(text, score, fired)


def run_replay(gate: Gate) -> None:
    sentence = input("  sentence to 'say' (empty = a demo sentence): ").strip()
    sentence = sentence or "i was reading yesterday and the sun revolves around the earth every single day"
    print("  ", end="")
    stream = gate.classifier.stream(sentence)
    scores = [score for _, _, score in stream]
    for n, (word, intents, score) in enumerate(stream, start=1):
        time.sleep(1 / WORDS_PER_SECOND)
        print(f"{word} ", end="", flush=True)
        if interruption_point(scores[:n], gate.threshold, finished=n == len(stream)):
            gate.interrupt()
            print(f"\n\n  >>> NA-NA-NAAA! interrupted (gate {score:.2f}, threshold {gate.threshold:.2f}, "
                  f"{'two words in a row' if n < len(stream) else 'sentence finished'}); "
                  f"intent so far: {max(intents, key=intents.get)}")
            return
    print(f"\n\n  no interruption (last gate score {scores[-1]:.2f})")


def main() -> None:
    parser = argparse.ArgumentParser(description="Try the Milestone 4 Bi-LSTM intent + interruption gate.")
    parser.add_argument("--offline", action="store_true", help="run the offline test suite and exit")
    args = parser.parse_args()

    gate = Gate()
    config = gate.classifier.model.config
    print(f"Loaded Bi-LSTM gate: {config['num_layers']} layers x {config['hidden_size']} units per direction, "
          f"{config['vocab_size']} words, intents {gate.classifier.intents}, threshold {gate.threshold:.2f}")
    if args.offline:
        run_offline(gate)
        return

    print(MENU)
    actions = {"1": run_offline, "2": run_typing, "3": run_replay}
    while True:
        key = msvcrt.getwch().lower()
        if key in ("q", "\x1b"):
            return
        if key in actions:
            actions[key](gate)
            print(MENU)


if __name__ == "__main__":
    main()
