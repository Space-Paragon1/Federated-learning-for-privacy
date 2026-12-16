.PHONY: install test lint format data train experiment figures clean

install:      ## editable install with dev extras
	pip install -e ".[dev]"

test:         ## unit + integration tests with coverage
	pytest --cov=fedpriv --cov-report=term-missing

lint:
	ruff check .

format:
	ruff check --fix .

data:         ## regenerate the synthetic dataset
	fedpriv data

train:        ## one DP-FedAvg run at epsilon = 4
	fedpriv train --config configs/dp_fedavg.yaml

experiment:   ## full multi-seed suite -> results/
	fedpriv experiment

figures:
	python -m fedpriv.viz.figures results/experiment_results.json

clean:
	rm -rf results .pytest_cache .ruff_cache .hypothesis .coverage htmlcov *.egg-info
