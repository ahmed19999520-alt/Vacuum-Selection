FROM python:3.10-slim
WORKDIR /app
COPY pyproject.toml requirements.txt README.md ./
COPY vacuum_selection ./vacuum_selection
COPY tests ./tests
RUN pip install --no-cache-dir -e ".[test]"
CMD ["python", "-m", "vacuum_selection", "run", "--out", "output", "--extras"]
