FROM ubuntu:24.04

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y \
    build-essential \
    cmake \
    libsystemc-dev \
    libsystemc \
    nlohmann-json3-dev \
    python3-pybind11 \
    pybind11-dev \
    python3-dev \
    python3-pip \
    python3-venv \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY . /app

RUN python3 -m venv .venv && \
    .venv/bin/python -m ensurepip --upgrade && \
    .venv/bin/python -m pip install --upgrade pip && \
    .venv/bin/python -m pip install -r requirements.txt

RUN mkdir -p build && cd build && cmake .. && make -j$(nproc)

ENV PYTHONPATH=/app:/app/.venv/lib/python3.12/site-packages
CMD ["python3", "-m", "pytest", "tests/", "-v"]
