.PHONY: install dev test lint serve mcp eval benchmark redteam docker-up docker-down clean

install:
	pip install -e ".[retrieval]"

dev:
	pip install -e ".[all,dev]"

test:
	PYTHONPATH=src python3 -m unittest discover -s tests -v

lint:
	ruff check src tests

serve:
	PYTHONPATH=src python3 -m aegis_rag.cli serve --host 0.0.0.0 --port 8000

mcp:
	PYTHONPATH=src python3 -m aegis_rag.mcp.server

eval:
	PYTHONPATH=src python3 -m aegis_rag.cli eval

benchmark:
	PYTHONPATH=src python3 -m aegis_rag.cli benchmark --top-k 3

redteam:
	PYTHONPATH=src python3 -m aegis_rag.cli redteam

docker-up:
	docker compose up --build -d

docker-down:
	docker compose down

clean:
	rm -rf build dist *.egg-info .pytest_cache .ruff_cache vector_store audit_logs
	find . -name "__pycache__" -type d -exec rm -rf {} +
