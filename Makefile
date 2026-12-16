.PHONY: install test lint format data train experiment figures docs report demo-gif net-demo docker-demo clean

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

docs:         ## refresh README tables, figures and the dashboard from docs/results
	python -m fedpriv.viz.figures docs/results/experiment_results.json
	python -m fedpriv.viz.tables docs/results/experiment_results.json README.md
	python -m fedpriv.viz.dashboard docs/results/experiment_results.json docs/index.html

CHROME ?= "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
report:       ## render docs/report/report.html to PDF with headless Chrome
	$(CHROME) --headless=new --disable-gpu --no-pdf-header-footer \
		--print-to-pdf="$(CURDIR)/docs/report/fedpriv-report.pdf" "file://$(CURDIR)/docs/report/report.html"

demo-gif:     ## record the dashboard explorer as the README GIFs (needs Node 22+ and Chrome)
	for theme in light dark; do \
		CHROME=$(CHROME) node scripts/record_dashboard.mjs build/demo-$$theme $$theme && \
		python scripts/frames_to_gif.py build/demo-$$theme docs/media/dashboard-$$theme.gif || exit 1; \
	done

net-demo:     ## coordinator + one OS process per school, over HTTP on localhost
	fedpriv net-demo --clients 8 --rounds 20 --secure-agg --straggler 7 --round-timeout 3

docker-demo:  ## the same across containers (needs Docker)
	fedpriv split --clients 8 --out-dir deploy/schools
	docker compose -f deploy/docker-compose.yml up --build --exit-code-from server

clean:
	rm -rf results .pytest_cache .ruff_cache .hypothesis .coverage htmlcov *.egg-info
