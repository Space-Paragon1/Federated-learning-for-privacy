# One image for the coordinator and every school; the command picks the role.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /app
COPY pyproject.toml README.md ./
COPY fedpriv ./fedpriv
RUN pip install . && useradd --create-home --uid 10001 fl
USER fl
ENTRYPOINT ["fedpriv"]
CMD ["--help"]
