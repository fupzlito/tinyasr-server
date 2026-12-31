# TinyASR Server

[日本語](README.ja.md) · [Container images](https://github.com/fupzlito/tinyasr-server/pkgs/container/tinyasr-server) · [Releases](https://github.com/fupzlito/tinyasr-server/releases)

Transcribe audio locally with [Telegram's TinyASR](https://huggingface.co/TelegramMessenger/TinyASR). This CPU-only Axum server exposes the OpenAI audio transcription API using the [Hermes-patched Rust library](https://github.com/NousResearch/hermes-asr/tree/bf5127252dd1d8854968869e32fd2f8fefb3c9e8/vendor/tinyasr). The image includes the models and an audio-only build of FFmpeg. Inference works offline.

## Mixed-language dictation

This fork of [Lqm1/tinyasr-server](https://github.com/Lqm1/tinyasr-server) uses [three Hermes patches](https://github.com/NousResearch/hermes-asr/tree/bf5127252dd1d8854968869e32fd2f8fefb3c9e8/patches) for initial words, speech after pauses and beam collapse. With beam search enabled, Hermes also runs greedy decoding on the same encoder output and uses it when the beam returns fewer than 90% as many tokens. This adds decoder work even on monolingual requests.

For English and Russian, build this checkout and set these variables on the existing service. Leave the multipart language field out for automatic switching.

```yaml
services:
  tinyasr:
    build: .
    image: tinyasr-server:local
    environment:
      TINYASR_LANGUAGE: auto
      TINYASR_SEGMENTED: "true"
      TINYASR_ALLOWED_LANGUAGES: "en,ru"
      TINYASR_CACHE_SIZE: "1"
```

The server borrows the pause-based approach from [OpenBot](https://github.com/openbot-hub/openbot/blob/main/apps/mobile/modules/speech/ios/SpeechModule.swift). Silero looks for roughly 700 ms of silence and leaves 300 ms of that pause for the next segment. Continuous speech is split near a low-energy point in the last three seconds of a 25-second window. TinyLID checks the language at each pause. The 25-second limit applies only to language detection. The server feeds consecutive windows in the same language to one TinyASR file decoder. It finishes that decoder only on a language change or at the end of the upload. TinyASR handles its own internal boundaries and punctuation, including ellipses. A fragment shorter than two seconds (including padding) with a TinyLID score below 0.5 keeps the preceding language. Brief switches and switches inside an uninterrupted sentence can still be missed. The existing model cache shares the EN/RU/UK pack. A second Silero pass and language detection per segment add some CPU work.

Explicit request languages and fixed server languages bypass segmentation. The filter only constrains automatic detection. Existing prompts and keywords apply independently to each decoder. Paragraph formatting operates across each continuous run of one language. The server returns one response with the original duration and global timestamps. In segmented mode the verbose language field reports the first segment that produced words, or `und` for an empty result. No live partial results are sent.

To check a running server with the above settings, run `python3 tests/mixed.py /path/to/hermes-asr/tests/clips` using the pinned Hermes checkout. The test compares long and cut-off English dictation and paused Russian speech with fixed-language decoding, then joins English and Russian FLEURS clips in both orders and checks the transcript and timeline. It uses curl and Python's standard library.

## Run the server

```sh
docker build -t tinyasr-server:local .
docker run --rm -p 127.0.0.1:8080:8080 tinyasr-server:local
```

The release workflow targets Linux AMD64 and ARM64. Build locally for unreleased branches.

| Tag | Included languages |
| --- | --- |
| `latest` or `X.Y.Z` | English, Japanese, Russian and Ukrainian |
| `full` or `X.Y.Z-full` | All 38 upstream ASR packs covering 75 languages and script variants |

In another terminal, send a recording to the running container.

```sh
curl -fsS http://127.0.0.1:8080/v1/audio/transcriptions \
  -F model=tinyasr -F file=@speech.wav -F language=en
```

By default, omit `language` to detect one language per recording with TinyLID. Detection is restricted to installed languages. Supply the language for short clips or when you know it in advance.

> [!IMPORTANT]
> The command above binds to localhost with authentication disabled. For shared deployments, set `API_KEY`, use a TLS reverse proxy and send `Authorization: Bearer <key>` to all `/v1` endpoints. Use a dedicated local key. The SDKs below use a placeholder for the unauthenticated example.

## OpenAI Python

Install `openai` and point the client at the local `/v1` URL.

```python
from pathlib import Path
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="local")
result = client.audio.transcriptions.create(
    model="tinyasr",
    file=Path("speech.wav"),
    response_format="verbose_json",
    timestamp_granularities=["word", "segment"],
)
print(result.text)
```

## Vercel AI SDK

Install `ai` and `@ai-sdk/openai`. Run the example on the server with Node.js.

```js
import { readFile } from 'node:fs/promises';
import { createOpenAI } from '@ai-sdk/openai';
import { transcribe } from 'ai';

const local = createOpenAI({
  baseURL: 'http://127.0.0.1:8080/v1',
  apiKey: 'local',
});

const result = await transcribe({
  model: local.transcription('tinyasr'),
  audio: await readFile('speech.wav'),
  providerOptions: { openai: { responseFormat: 'verbose_json' } },
});
console.log(result.text, result.segments);
```

## API compatibility

Use the [OpenAPI 3.1 description](openapi.yaml) to generate a client or import the endpoints into an API tool.

- `GET /health` is public. A ready server returns `{"status":"ok"}`.
- `GET /v1/models` and `GET /v1/models/{id}` expose `tinyasr` and its compatibility alias `whisper-1`. Both use TinyASR.
- `POST /v1/audio/transcriptions` accepts multipart form data. Include one `file` and a `model`. Common inputs include WAV, MP3, FLAC, M4A/MP4, Ogg, WebM, AAC and AIFF. FFmpeg selects the first audio stream and converts it to 16 kHz mono.
- `response_format` accepts `json` (default), `text`, `verbose_json`, `srt` and `vtt`. For `verbose_json`, repeat `timestamp_granularities[]` with `word` and/or `segment` (default). Times are in seconds. Word boundaries follow the model and may span an entire Japanese sentence.
- `language` accepts an installed language code or supported script, e.g. `ja`, `ja-Hira`, `ja-Kana`, `zh-Hant`. A single `languages[]` value also works. Silence with automatic detection produces an empty transcript and language `und`.
- Send `prompt` for automatic vocabulary extraction or repeated `keywords[]` for explicit phrases. Both use TinyASR context biasing. Other accepted options are `temperature=0`, `stream=false` and `chunking_strategy=auto`.

Streaming responses, translations, diarization and log probabilities are unsupported. For clients requiring Whisper's segment schema, `tokens` is empty and `temperature`, `avg_logprob`, `compression_ratio` and `no_speech_prob` are zero placeholders. Do not use those values as confidence scores.

Errors use the OpenAI `error` object. Invalid audio or parameters return 400, invalid credentials 401, unknown models 404, upload timeouts 408, size/duration limits 413 and a busy server 429 with `Retry-After`.

## Configuration

Pass environment variables with Docker's `-e` or `--env-file`. This example enables authentication and defaults to Japanese. Set `API_KEY` in your shell first.

```sh
docker run --rm -p 127.0.0.1:8080:8080 -e API_KEY -e TINYASR_LANGUAGE=ja \
  tinyasr-server:local
```

| Variable | Docker default | Effect |
| --- | --- | --- |
| `BIND_ADDR` | `0.0.0.0:8080` | Listen address inside the container |
| `API_KEY` | unset | Bearer authentication. An explicitly empty value fails startup |
| `MAX_UPLOAD_MB` | `25` | File size in MiB. Uploads have a 120-second deadline |
| `MAX_AUDIO_SECONDS` | `1800` | Maximum decoded duration |
| `MAX_CONCURRENT_REQUESTS` | `2` | Concurrent uploads and transcriptions combined |
| `TINYASR_MODEL_DIR` | `/models` | Uncompressed official model files |
| `TINYASR_LANGUAGE` | `auto` | Default language. Request language takes precedence |
| `TINYASR_SEGMENTED` | `false` | Set to `true` for pause-based automatic language switching |
| `TINYASR_ALLOWED_LANGUAGES` | unset | Comma-separated installed base codes for TinyLID, e.g. `en,ru`. Invalid entries fail startup. Unset allows all installed languages |
| `TINYASR_THREADS` | Up to 4 available CPUs | Threads per model, including the caller |
| `TINYASR_BEAM` | `4` | Beam width, 1–64. Use 1 for greedy decoding |
| `TINYASR_PARAGRAPHS` | `true` | TinyPar formatting of long transcripts |
| `TINYASR_CONTEXT_SCORE` | `1.3` | Positive vocabulary bias score |
| `TINYASR_HOTWORDS` | unset | Comma-separated phrases used in the absence of a prompt or keywords |
| `TINYASR_CACHE_SIZE` | `2` | Number of recently used ASR packs retained in memory |

Uploads use anonymous temporary files. For a read-only root filesystem, add `--read-only --tmpfs /tmp:rw,noexec,nosuid,size=64m`. Size the temporary storage for the upload limit multiplied by the number of concurrent requests. No database or persistent storage is required.

## Build and release

```sh
docker build -t tinyasr-server .
docker build --target full -t tinyasr-server:full .
```

For native development, use stable Rust with edition 2024 support and FFmpeg with the `fd` protocol. Run `cargo fmt --check`, `cargo clippy --locked --all-targets -- -D warnings` and `cargo test --locked`. Cargo fetches the pinned Hermes runtime. Docker fetches the model files separately. To run natively, extract the [matching models](https://github.com/dkaraush/tinyasr/tree/c2e03f26442ab2e4b9e14c3919a85eede2f86d84/models) into `models/` and run `cargo run --release --locked`. Include at least one `.tzf` pack, `silero_vad.onnx`, `tinylid.bin` for automatic detection and `tinypar.tpar` for paragraph formatting. Native builds bind to `127.0.0.1:8080`.

[GitHub Actions](.github/workflows/ci.yml) runs Rust checks, builds on native AMD64 and ARM64 runners, and tests the container with OpenAI Python, OpenAI Node and Vercel AI SDK clients. On `master`, [git-cliff](cliff.toml) derives the next version from Conventional Commits. Breaking changes bump major, `feat` bumps minor and `fix`, `perf` or `revert` bump patch. Other non-breaking commits do not release. Both image manifests are published before the GitHub release and tag are created. The workflow uses the built-in GitHub token.

The [server](LICENSE) and [upstream code and models](https://github.com/dkaraush/tinyasr/tree/c2e03f26442ab2e4b9e14c3919a85eede2f86d84) use GPL-3.0-or-later and Apache-2.0, respectively. The [Dockerfile](Dockerfile) pins the source and build configuration for [FFmpeg](https://ffmpeg.org/releases/ffmpeg-9.1.tar.xz), built under LGPL-2.1-or-later.
