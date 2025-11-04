.PHONY: install format lint test ingest ingest-sample eval agents

install:
	python -m venv .venv && . .venv/bin/activate && pip install -r requirements.txt

format:
	ruff check --fix .
	black .

lint:
	ruff check .
	black --check .
	mypy backend app agents

test:
	pytest -q --cov=backend/services --cov-report=term-missing

ingest:
	@if [ "$(SAMPLE)" = "true" ]; then \
		echo "Ingesting sample PDFs"; \
	else \
		echo "Running agents from configuration"; \
	fi
	python -m agents.run_agents run --path agents/agents.yaml

ingest-sample:
	python -m agents.run_agents run --path agents/agents.yaml

eval:
	python -m backend.services.eval_harness --index data/indices --qas data/eval/seed_qa.json

agents:
	python -m agents.run_agents
