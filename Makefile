.PHONY: install test api samples clean lint

install:
	pip install -r requirements.txt

test:
	pytest -q

api:
	uvicorn app.api:app --reload --port 8000

samples:
	python scripts/generate_samples.py

diagram:
	python -c "from app.orchestrator.graph import get_runner; print(get_runner().diagram())"

clean:
	rm -rf outputs uploads .cache .pytest_cache **/__pycache__
