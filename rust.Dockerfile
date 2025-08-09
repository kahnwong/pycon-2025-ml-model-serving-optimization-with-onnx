# need to pin to bookwork: <https://github.com/pykeio/ort/issues/374>
FROM rust:1.89-bookworm AS build

WORKDIR /build

COPY Cargo.lock Cargo.toml ./
RUN mkdir src && echo "fn main() {}" > src/main.rs
RUN cargo fetch

COPY src src
RUN cargo build --release && \
    strip target/release/pycon-2025-ml-model-serving-optimization-with-onnx && \
    cp ./target/release/pycon-2025-ml-model-serving-optimization-with-onnx /pycon-2025-ml-model-serving-optimization-with-onnx

# hadolint ignore=DL3007
FROM debian:bookworm AS deploy

COPY --from=build /pycon-2025-ml-model-serving-optimization-with-onnx /
COPY data /data

EXPOSE 8080
CMD ["/pycon-2025-ml-model-serving-optimization-with-onnx"]
