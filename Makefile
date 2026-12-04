.PHONY: test run bench docker-build docker-run clean

PYTHON ?= python

test:
	$(PYTHON) -m pytest

run:
	$(PYTHON) -m src.cli run --input data/sample_evaluation.json --benchmark-count 10000

bench:
	$(PYTHON) -m src.cli benchmark --count 25000 --repeats 5

docker-build:
	docker build -t yubi-bond-pricer:1.0.0 .

docker-run: docker-build
	docker run --rm yubi-bond-pricer:1.0.0

clean:
	rm -rf .pytest_cache __pycache__ src/__pycache__ tests/__pycache__ output/
