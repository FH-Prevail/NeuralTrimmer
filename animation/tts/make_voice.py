"""Synthesize the voice-over with Kokoro (local, Apache-2.0) and record each clip's length for the video.

Writes animation/public/voice/sNN.wav and animation/src/voice.json ({"s01": seconds, ...}).
Run from animation/:  tts/.venv/bin/python tts/make_voice.py
Model files (not in git): tts/models/kokoro-v1.0.onnx and tts/models/voices-v1.0.bin from
github.com/thewh1teagle/kokoro-onnx/releases (model-files-v1.0).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import soundfile as sf
from kokoro_onnx import Kokoro

HERE = Path(__file__).resolve().parent
ANIM = HERE.parent
OUT = ANIM / "public" / "voice"


def main():
    cfg = json.loads((HERE / "narration.json").read_text())
    kokoro = Kokoro(str(HERE / "models/kokoro-v1.0.onnx"), str(HERE / "models/voices-v1.0.bin"))
    OUT.mkdir(parents=True, exist_ok=True)
    lengths = {}
    for scene, text in cfg["scenes"].items():
        samples, rate = kokoro.create(text, voice=cfg["voice"], speed=cfg["speed"], lang="en-us")
        samples = np.asarray(samples, dtype=np.float32)
        # trim leading/trailing silence, then add 0.15 s of quiet at both ends
        loud = np.flatnonzero(np.abs(samples) > 0.01)
        if len(loud):
            samples = samples[max(0, loud[0] - int(0.05 * rate)): loud[-1] + int(0.1 * rate)]
        pad = np.zeros(int(0.15 * rate), dtype=np.float32)
        samples = np.concatenate([pad, samples, pad])
        sf.write(OUT / f"{scene}.wav", samples, rate)
        lengths[scene] = round(len(samples) / rate, 3)
        print(f"{scene}: {lengths[scene]:5.1f} s, {len(text.split())} words")
    (ANIM / "src" / "voice.json").write_text(json.dumps(lengths, indent=1))
    print("total", round(sum(lengths.values()), 1), "s")


if __name__ == "__main__":
    main()
