from __future__ import annotations

import argparse
import time

from assistant.audio_io import SpeakerSink
from assistant.dialogue_data import MODES, TONES, detokenize
from assistant.models.bilstm_gate import GateClassifier, interruption_point
from assistant.models.transformer_dialogue import DialogueModel
from assistant.nlp_data import normalize
from assistant.voice_dsp import Voice, load_interruption_clip, render_radio_line, synthesize

NORMAL_VOICE = Voice(rate="+0%", pitch="+0Hz")
TOP_K, TEMPERATURE = 5, 0.8
TO_NORMAL_WORDS = {"normal", "regular", "off", "stop", "drop", "normally"}

HELP = f"""
  Type anything you would say to the assistant. Commands:
    /normal  /alastor            switch mode (or just ask: "switch to radio mode", "go back to your normal voice")
    /tone calm|energetic|urgent  the vocal tone Milestone 3's GRU would have heard
    /sample                      toggle greedy decoding <-> top-k sampling (k={TOP_K}, temperature {TEMPERATURE})
    /voice                       toggle speaking replies (Alastor through the radio filter; needs internet for TTS)
    /demo                        run a scripted tour in both modes
    /quit
"""

DEMO = [
    ("normal", "calm", "set a timer for 12 minutes"),
    ("alastor", "calm", "set a timer for 12 minutes"),
    ("normal", "urgent", "remind me to email my professor tonight"),
    ("alastor", "urgent", "remind me to email my professor tonight"),
    ("alastor", "calm", "what time is it"),
    ("normal", "calm", "what time is it in tokyo"),
    ("normal", "calm", "who are you"),
    ("alastor", "calm", "who are you"),
    ("alastor", "energetic", "are you evil"),
    ("normal", "calm", "the sun revolves around the earth"),
    ("alastor", "calm", "the sun revolves around the earth"),
    ("alastor", "calm", "i am pretty sure the capital of france is berlin"),
    ("normal", "calm", "honestly a spider has six legs"),
    ("alastor", "calm", "the earth revolves around the sun"),
    ("alastor", "calm", "what if the moon were made of cheese"),
    ("alastor", "calm", "does the sun revolve around the earth"),
    ("alastor", "calm", "my toaster is jealous of the microwave"),
    ("normal", "calm", "switch to radio mode"),
]


class Assistant:
    def __init__(self):
        self.gate = GateClassifier.load()
        self.dialogue = DialogueModel.load()
        self.speaker = SpeakerSink()
        self.mode, self.tone = "normal", "calm"
        self.sampling, self.voice = False, False
        self._clip = None

    def interruption_clip(self):
        if self._clip is None:
            self._clip = load_interruption_clip()
        return self._clip

    def respond(self, utterance: str) -> None:
        words = normalize(utterance).split()
        if not words:
            return
        stream = self.gate.stream(utterance)
        scores = [score for _, _, score in stream]
        fired = interruption_point(scores, self.gate.threshold, finished=True)
        interrupted = fired is not None and fired < len(words)
        heard = " ".join(words[:fired]) if interrupted else utterance
        intents = stream[(fired if interrupted else len(stream)) - 1][1]
        intent = max(intents, key=intents.get)

        if interrupted:
            print(f"    [Bi-LSTM gate] cut you off after '{heard}' (score {scores[fired - 1]:.2f})")
            if self.voice:
                self.speaker.play(self.interruption_clip(), blocking=True)
        print(f"    [Bi-LSTM] intent {intent} ({intents[intent]:.2f})   [mode {self.mode}, tone {self.tone}, "
              f"{'top-k' if self.sampling else 'greedy'}]")

        start = time.perf_counter()
        tokens = self.dialogue.reply(self.mode, self.tone, intent, heard, interrupted,
                                     top_k=TOP_K if self.sampling else 0, temperature=TEMPERATURE)
        elapsed = (time.perf_counter() - start) * 1000
        text = detokenize(tokens, time.strftime("%I:%M %p").lstrip("0").lower())
        print(f"  {'ALASTOR' if self.mode == 'alastor' else 'ASSISTANT'}: {text}   ({elapsed:.0f} ms)")
        if self.voice:
            self.speak(text)
        if intent == "persona_switch":
            self.mode = "normal" if TO_NORMAL_WORDS & set(words) else "alastor"
            print(f"    (now in {self.mode} mode)")

    def speak(self, text: str) -> None:
        try:
            audio = render_radio_line(text) if self.mode == "alastor" else synthesize(text, NORMAL_VOICE)
        except Exception as error:
            print(f"    (could not synthesize speech: {error})")
            return
        self.speaker.play(audio, blocking=True)

    def command(self, line: str) -> bool:
        parts = line.split()
        name = parts[0].lower()
        if name in ("/quit", "/exit", "/q"):
            return False
        if name[1:] in MODES:
            self.mode = name[1:]
        elif name == "/tone" and len(parts) > 1 and parts[1] in TONES:
            self.tone = parts[1]
        elif name == "/sample":
            self.sampling = not self.sampling
        elif name == "/voice":
            self.voice = not self.voice
        elif name == "/demo":
            self.demo()
        else:
            print(HELP)
        print(f"    mode {self.mode}, tone {self.tone}, {'top-k sampling' if self.sampling else 'greedy'}, "
              f"voice {'on' if self.voice else 'off'}")
        return True

    def demo(self) -> None:
        saved = self.mode, self.tone
        for mode, tone, utterance in DEMO:
            self.mode, self.tone = mode, tone
            print(f"\n  you ({mode}/{tone}): {utterance}")
            self.respond(utterance)
        self.mode, self.tone = saved


def main() -> None:
    parser = argparse.ArgumentParser(description="Chat with the Milestone 5 Transformer (Normal / Alastor mode).")
    parser.add_argument("--demo", action="store_true", help="run the scripted tour and exit")
    args = parser.parse_args()

    assistant = Assistant()
    config = assistant.dialogue.model.config
    print(f"Loaded dialogue Transformer ({config['num_encoder_layers']}+{config['num_decoder_layers']} layers, "
          f"d_model {config['d_model']}, {config['nhead']} heads) and the Milestone 4 Bi-LSTM gate "
          f"(threshold {assistant.gate.threshold:.2f})")
    if args.demo:
        assistant.demo()
        return
    print(HELP)
    while True:
        try:
            line = input(f"\n  you ({assistant.mode}/{assistant.tone}): ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if line.startswith("/"):
            if not assistant.command(line):
                return
        elif line:
            assistant.respond(line)


if __name__ == "__main__":
    main()
