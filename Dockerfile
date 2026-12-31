# syntax=docker/dockerfile:1
FROM rust:1.100.1-slim-trixie@sha256:ad7ede69a91f2774ba938f9beeb7971568f056854f269b7be7b27cfb4d72062e AS builder

FROM builder AS deps
WORKDIR /app
COPY Cargo.toml Cargo.lock ./
COPY src/main.rs src/main.rs
RUN cargo fetch --locked && mkdir /licenses && \
    cd "$CARGO_HOME"/git/checkouts/hermes-asr-*/* && cp LICENSE NOTICE /licenses/

FROM deps AS build
COPY src src
RUN cargo build --release --locked

# The pinned TinyASR checkout contains the matching quantized models.
FROM builder AS models
# Hermes vendors only the runtime. Fetch weights from its exact UPSTREAM revision.
ADD https://github.com/dkaraush/tinyasr.git#c2e03f26442ab2e4b9e14c3919a85eede2f86d84:models /packed
RUN mkdir /models /extra && cd /packed && \
    for file in *.gz; do gzip -dc "$file" > "/extra/${file%.gz}" || exit 1; done && \
    mv /extra/en-ru-uk.tzf /extra/ja.tzf /extra/silero_vad.onnx \
       /extra/tinylid.bin /extra/tinypar.tpar /models/

# Only audio decoders and descriptor I/O. No network or filesystem protocols.
FROM builder AS ffmpeg
RUN apt-get update && apt-get install -y --no-install-recommends make nasm xz-utils
ADD --checksum=sha256:1a4d394ae63d190a526cd052eb4415c156b5c5e2df37efab41a7de0b8fde2433 https://ffmpeg.org/releases/ffmpeg-9.1.tar.xz /tmp/ffmpeg.tar.xz
WORKDIR /ffmpeg
RUN tar -xf /tmp/ffmpeg.tar.xz --strip-components=1 && \
    ./configure --disable-everything --disable-autodetect --disable-network \
        --disable-doc --disable-debug --disable-ffprobe --disable-ffplay \
        --enable-protocol=fd,pipe --enable-filter=aresample,aformat,anull \
        --enable-demuxer=aac,aiff,flac,matroska,mov,mp3,ogg,wav \
        --enable-parser=aac,flac,mpegaudio,opus,vorbis \
        --enable-decoder=aac,alac,flac,mp2,mp3,mp3float,opus,vorbis,pcm* \
        --enable-encoder=pcm_s16le --enable-muxer=pcm_s16le && \
    make -j"$(nproc)" ffmpeg

FROM gcr.io/distroless/cc-debian13:nonroot@sha256:147226966a55b5d45e282d5c504872f2b0abcc2ef2a3a7eba44f8e175f872bdd AS base
COPY --from=ffmpeg /ffmpeg/ffmpeg /usr/local/bin/ffmpeg
COPY --from=ffmpeg /ffmpeg/COPYING.LGPLv2.1 /usr/share/doc/ffmpeg/COPYING.LGPLv2.1
COPY --from=models /models /models
COPY --from=build /app/target/release/tinyasr-server /usr/local/bin/tinyasr-server
COPY --from=deps /licenses /usr/share/doc/hermes-asr
COPY LICENSE /usr/share/doc/tinyasr-server/LICENSE
ENV BIND_ADDR=0.0.0.0:8080 TINYASR_MODEL_DIR=/models
EXPOSE 8080
ENTRYPOINT ["/usr/local/bin/tinyasr-server"]

FROM base AS full
COPY --from=models /extra /models

FROM base AS default
