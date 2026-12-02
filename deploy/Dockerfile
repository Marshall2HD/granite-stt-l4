# Minimal runtime container matching static-glibc ubuntu:24.04 + NVIDIA driver mount
# Stage the compiled binary built with:
#   cargo oxide build --arch sm_89 -- --release
FROM ubuntu:24.04

RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates \
    && rm -rf /var/lib/apt/lists/*

COPY target/release/granite-stt-l4 /usr/local/bin/granite-stt-l4

ENV HOST=0.0.0.0 \
    PORT=8000 \
    MODEL_DIR=/models/granite-speech-5.0-470m-turboctc \
    MODEL_NAME=ibm-granite/granite-speech-5.0-470m-turboctc \
    LD_LIBRARY_PATH=/usr/local/nvidia/lib64:/usr/lib/x86_64-linux-gnu

EXPOSE 8000
ENTRYPOINT ["/usr/local/bin/granite-stt-l4", "serve"]
