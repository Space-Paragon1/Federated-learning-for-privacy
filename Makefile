.PHONY: install test lint format data train experiment figures net-demo docker-demo clean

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

net-demo:     ## coordinator + one OS process per school, over HTTP on localhost
	fedpriv net-demo --clients 8 --rounds 20 --secure-agg --straggler 7 --round-timeout 3

docker-demo:  ## the same across containers (needs Docker)
	fedpriv split --clients 8 --out-dir deploy/schools
	docker compose -f deploy/docker-compose.yml up --build --exit-code-from server

clean:
	rm -rf results .pytest_cache .ruff_cache .hypothesis .coverage htmlcov *.egg-info
