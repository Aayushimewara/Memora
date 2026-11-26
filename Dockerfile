FROM python:3.12-slim
WORKDIR /app
COPY pyproject.toml README.md ./
COPY memora ./memora
RUN pip install --no-cache-dir .
RUN useradd --create-home app && mkdir /data && chown app /data
USER app
ENV MEMORA_DB=/data/memora.db
EXPOSE 8000
CMD ["uvicorn", "memora.api:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]
