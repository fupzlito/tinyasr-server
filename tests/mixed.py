"""Check an EN/RU segmented server with FLEURS clips from the pinned Hermes checkout.

python3 tests/mixed.py /path/to/hermes-asr/tests/clips [http://localhost:8080]
Requires curl. Set API_KEY for a protected server. Does not download audio.
"""
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import wave


def audio(clips, order):
    buf = io.BytesIO()
    with wave.open(buf, "wb") as out:
        out.setparams((1, 2, 16000, 0, "NONE", ""))
        for lang in order:
            with wave.open(str(clips / (lang + ".wav")), "rb") as src:
                assert src.getparams()[:3] == (1, 2, 16000)
                out.writeframes(src.readframes(src.getnframes()))
            out.writeframes(bytes(32000))
    return buf.getvalue()


def transcribe(base, wav, *fields):
    cmd = ["curl", "-fsS", "-F", "model=tinyasr", "-F", "file=@-;filename=clip.wav"]
    if os.getenv("API_KEY"):
        cmd.extend(["-H", "Authorization: Bearer " + os.environ["API_KEY"]])
    for field in fields:
        cmd.extend(["-F", field])
    return subprocess.check_output(cmd + [base + "/v1/audio/transcriptions"], input=wav)


def main():
    clips = Path(sys.argv[1])
    base = sys.argv[2] if len(sys.argv) > 2 else "http://localhost:8080"
    for order in (["en", "ru"], ["ru", "en"], ["en", "ru"] * 2):
        wav = audio(clips, order)
        data = json.loads(transcribe(base, wav, "response_format=verbose_json",
                                     "timestamp_granularities[]=word",
                                     "timestamp_granularities[]=segment"))
        print(order, data["language"], data["text"])
        assert data["language"] == order[0]
        assert abs(data["duration"] - (len(wav) - 44) / 32000) < 0.001
        text = data["text"].lower()
        for lang in order:
            marker = {"en": "research", "ru": "япони"}[lang]
            assert marker in text, marker
            text = text.split(marker, 1)[1]
        for items in (data["words"], data["segments"]):
            assert items and all(0 <= x["start"] <= x["end"] <= data["duration"] + .001 for x in items)
            assert all(a["start"] <= b["start"] for a, b in zip(items, items[1:]))
            assert items[-1]["end"] > data["duration"] - 4
    forced = json.loads(transcribe(base, wav, "response_format=verbose_json", "language=ru"))
    assert forced["language"] == "ru"


if __name__ == "__main__":
    main()
