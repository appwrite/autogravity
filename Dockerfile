# syntax=docker/dockerfile:1@sha256:572cebbc2b15e6f84c077742952674889cb63cd5e9b80abdffcbe587b6f19183

# Microsoft no longer serves the ONNX Runtime release archives from GitHub, so the
# library comes from the official Microsoft.ML.OnnxRuntime NuGet package. Its
# linux-x64 and linux-arm64 libonnxruntime.so are the same files the 1.23.2
# release archives shipped, checked by hash below.
FROM scratch AS onnxruntime
ADD --checksum=sha256:25fe172f7fcdf34f2b5b02c8b997f6b88abc282956849d4af4335af23d0c4e4a \
    https://api.nuget.org/v3-flatcontainer/microsoft.ml.onnxruntime/1.23.2/microsoft.ml.onnxruntime.1.23.2.nupkg /onnxruntime.nupkg

FROM golang:1.27-bookworm@sha256:ce59b41415e2524ae99926fe1f37ce48ba8c194dcbd2a56a65436cdcefa2bd34 AS builder
ARG VERSION=dev
ARG COMMIT=unknown
ARG TARGETARCH
COPY --from=onnxruntime /onnxruntime.nupkg /tmp/onnxruntime.nupkg
RUN apt-get update \
    && apt-get install -y --no-install-recommends unzip \
    && rm -rf /var/lib/apt/lists/* \
    && case "${TARGETARCH}" in \
      amd64) rid=linux-x64; sum=13ab8084954fa4a47c777880180b90810d6020f021441395712b48a75b74c68b ;; \
      arm64) rid=linux-arm64; sum=648ffa64fbe027ae27139109410900cf776a030dec2dbbac51053318cc44c286 ;; \
      *) echo "unsupported TARGETARCH ${TARGETARCH}" >&2; exit 1 ;; \
    esac \
    && mkdir -p /opt/onnxruntime/lib \
    && unzip -j -q /tmp/onnxruntime.nupkg \
      "runtimes/${rid}/native/libonnxruntime.so" \
      "runtimes/${rid}/native/libonnxruntime_providers_shared.so" \
      -d /opt/onnxruntime/lib \
    && cd /opt/onnxruntime/lib \
    && echo "${sum}  libonnxruntime.so" | sha256sum -c - \
    && mv libonnxruntime.so libonnxruntime.so.1.23.2 \
    && ln -s libonnxruntime.so.1.23.2 libonnxruntime.so.1 \
    && ln -s libonnxruntime.so.1 libonnxruntime.so \
    && chmod 0755 libonnxruntime.so.1.23.2 libonnxruntime_providers_shared.so \
    && rm /tmp/onnxruntime.nupkg
ADD --checksum=sha256:8d10d2f3bb75ae3b6d527c77944fc5e7dcd94b29809d47a739a7a728a912b491 --chmod=0444 \
    https://github.com/danielgatis/rembg/releases/download/v0.0.0/u2net.onnx /opt/models/u2net.onnx
COPY models/u2net-int8.onnx /opt/models/u2net-int8.onnx
COPY models/face_detection_yunet_2023mar.onnx /opt/models/face_detection_yunet_2023mar.onnx
COPY models/README.md models/U2NET_LICENSE models/YUNET_LICENSE models/FOCALNET_LICENSE /opt/models/
COPY models/optional/ /tmp/focalnet-optional/
ARG REQUIRE_FOCALNET_MODEL=0
RUN echo "b340186f56660b6665e494aab912e5f8e9adbc2317181c77fd01aa226f06553b  /opt/models/u2net-int8.onnx" | sha256sum -c -
RUN echo "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4  /opt/models/face_detection_yunet_2023mar.onnx" | sha256sum -c -
RUN if [ -f /tmp/focalnet-optional/focalnet-human.onnx ]; then \
      echo "59164c601c98cea3f62b25166710831dac63e1a872fc64767c65316ad5385439  /tmp/focalnet-optional/focalnet-human.onnx" | sha256sum -c - \
      && cp /tmp/focalnet-optional/focalnet-human.onnx /opt/models/focalnet-human.onnx; \
    elif [ "${REQUIRE_FOCALNET_MODEL}" = "1" ]; then \
      echo "focalnet-human.onnx is required for this build" >&2; \
      exit 1; \
    else \
      echo "FocalNet weights not bundled; MODEL_BACKEND=focalnet will fail at startup"; \
    fi

WORKDIR /src
COPY go.mod go.sum ./
RUN go mod download
COPY . .
RUN CGO_ENABLED=1 go build -trimpath \
    -ldflags="-s -w -X main.version=${VERSION} -X main.commit=${COMMIT}" \
    -o /out/autogravity ./cmd/autogravity

FROM debian:bookworm-slim@sha256:e67eeead736ff7bbe258ef088bff683635c561b1fcfefad0806c1df4ab49ce0e
RUN apt-get update \
    && apt-get upgrade -y \
    && apt-get install -y --no-install-recommends curl libgomp1 \
    && rm -rf /var/lib/apt/lists/*
COPY --from=builder /out/autogravity /usr/local/bin/autogravity
COPY --chmod=0555 healthcheck.sh /usr/local/bin/healthcheck
COPY --from=builder /opt/onnxruntime/lib /opt/onnxruntime/lib
COPY --from=builder /opt/models /opt/models
WORKDIR /opt
ENV ADDR=:8080 \
    MODEL_PRECISION=int8 \
    ONNXRUNTIME_LIB=/opt/onnxruntime/lib/libonnxruntime.so.1.23.2
USER 65532:65532
EXPOSE 8080
HEALTHCHECK --interval=30s --timeout=3s --start-period=15s --retries=3 \
  CMD ["healthcheck"]
ENTRYPOINT ["/usr/local/bin/autogravity"]
