# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Aaron K. Clark
#
# embed-clamp is pure standard library, so the image is just Python + one file.
#   docker build -t embed-clamp .
#   docker run --rm -p 8085:8085 \
#     -e EMBED_CLAMP_UPSTREAM=http://host.docker.internal:8082 \
#     -e EMBED_CLAMP_HOST=0.0.0.0 \
#     embed-clamp
FROM python:3-slim

WORKDIR /app
COPY embed_clamp.py .

# Bind on all interfaces inside the container by default; override with EMBED_CLAMP_*.
ENV EMBED_CLAMP_HOST=0.0.0.0 \
    EMBED_CLAMP_PORT=8085 \
    EMBED_CLAMP_UPSTREAM=http://127.0.0.1:8082

EXPOSE 8085
ENTRYPOINT ["python3", "embed_clamp.py"]
