# Runs RecallML audits inside your own infrastructure. The image needs the network only to build.
#   docker build -t recallml .                               scikit-learn models, vector stores, certificates
#   docker build -t recallml:llm --build-arg EXTRAS=llm .    language models and LoRA (much larger: PyTorch)
# Pickled scikit-learn models should be opened with the version that wrote them:
#   docker build -t recallml --build-arg PINS="scikit-learn==1.7.2" .
ARG BASE_IMAGE=python:3.13-slim
FROM ${BASE_IMAGE}
ARG EXTRAS=""
ARG PINS=""
WORKDIR /src
COPY pyproject.toml README.md LICENSE ./
COPY recallml ./recallml
RUN pip install --no-cache-dir ".${EXTRAS:+[$EXTRAS]}" $PINS && rm -rf /src/*
# keys are mounted, never baked in; caches go to /tmp so that the root filesystem can be read-only
ENV RECALLML_HOME=/keys HOME=/tmp HF_HOME=/tmp/hf HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
RUN mkdir /keys /work && chown 10001:10001 /keys /work
USER 10001:10001
WORKDIR /work
ENTRYPOINT ["recallml"]
