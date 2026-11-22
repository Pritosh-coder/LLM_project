.PHONY: install test lint
install:
	python -m pip install -r requirements.txt
test:
	python -m pytest
lint:
	ruff check .
