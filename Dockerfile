FROM python:3.12-slim-trixie
RUN apt-get update && apt-get install -y --no-install-recommends iverilog yosys \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY pyproject.toml ./
COPY src ./src
RUN --mount=type=secret,id=ca,target=/run/secrets/ca \
    if [ -f /run/secrets/ca ]; then export PIP_CERT=/run/secrets/ca; fi && \
    pip install --no-cache-dir . && mkdir runs && chown 1000 runs
USER 1000
ENTRYPOINT ["verilog-agent"]
CMD ["demo"]
