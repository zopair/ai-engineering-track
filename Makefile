.PHONY: install test eval serve demo check clean

install:
	pip install -r requirements.txt

test:
	python3 -m pytest -q

eval:
	python3 -m aitrack.evals

serve:
	uvicorn aitrack.service:app --reload --port 8000

demo:
	python3 -m aitrack.cli demo

check:
	bash scripts/run_checks.sh

clean:
	find . -name __pycache__ -type d -exec rm -rf {} + ; rm -rf .pytest_cache
