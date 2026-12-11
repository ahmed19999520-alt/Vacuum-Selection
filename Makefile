PY ?= python3

.PHONY: install test reproduce quick enumerate clean docker

install:
	$(PY) -m pip install -e ".[test]"

test:
	$(PY) -m pytest -q

reproduce:
	$(PY) -m vacuum_selection run --out output --extras

quick:
	$(PY) -m vacuum_selection run --out output_quick --quick

enumerate:
	$(PY) -m vacuum_selection enumerate

docker:
	docker build -t vacuum-selection:1.0.0 .
	docker run --rm -v $(PWD)/output:/app/output vacuum-selection:1.0.0

clean:
	rm -rf output output_quick .pytest_cache build *.egg-info
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
