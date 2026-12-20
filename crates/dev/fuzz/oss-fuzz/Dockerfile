FROM gcr.io/oss-fuzz-base/base-builder-rust:latest@sha256:3ed8bf79986e2c6b008d871c387303c9f9a01d21f92a559dc5e4ce17ea5a2ef8

# Install system dependencies needed for foundation
RUN apt-get update && apt-get install -y \
    libjpeg-dev libsharpyuv-dev libde265-dev libaom-dev libdav1d-dev \
    pkg-config cmake ninja-build curl sudo

COPY . $SRC/modern-format-boost
WORKDIR $SRC/modern-format-boost

COPY crates/dev/fuzz/oss-fuzz/build.py $SRC/build.py
RUN chmod +x $SRC/build.py
