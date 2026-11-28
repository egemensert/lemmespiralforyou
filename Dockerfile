# The study server as one container (Cloudflare Containers; any Docker host works too).
# Built from this folder, not from git: data/nrc_vad/words.csv (gitignored, needed for the feeling
# scores) is copied in; secrets are not (.dockerignore), they arrive as environment variables.
FROM --platform=linux/amd64 python:3.12-slim

ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY . .

EXPOSE 8080
# One process: live sessions are kept in memory, so one worker, one instance.
CMD ["uvicorn", "server:app", "--host", "0.0.0.0", "--port", "8080", "--proxy-headers", "--forwarded-allow-ips", "*"]
