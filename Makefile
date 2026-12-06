.PHONY: install lint format test demo hdfs report dashboard dashboard-demo docker-build docker-run

HDFS_LOG    ?= data/raw/HDFS_v1/HDFS.log
SAMPLE_FRAC ?= 1.0
ARTIFACTS   ?= artifacts

install:            ## install all dependencies
	uv sync --all-extras

lint:               ## ruff lint + format check
	uv run ruff check .
	uv run ruff format --check .

format:
	uv run ruff check . --fix
	uv run ruff format .

test:
	uv run pytest --cov=loganomaly --cov-report=term-missing

demo:               ## whole pipeline on synthetic data, no download needed
	uv run loganomaly demo --out artifacts/demo

hdfs:               ## parse + train on Loghub HDFS_v1 (SAMPLE_FRAC=0.1 for a quick run)
	uv run loganomaly parse --log $(HDFS_LOG) --out $(ARTIFACTS) --sample-frac $(SAMPLE_FRAC)
	uv run loganomaly train --out $(ARTIFACTS)

report:             ## results + error analysis -> artifacts/report.md
	uv run loganomaly report --out $(ARTIFACTS)

dashboard:
	uv run streamlit run app/streamlit_app.py -- --artifacts $(ARTIFACTS)

dashboard-demo: demo
	uv run streamlit run app/streamlit_app.py -- --artifacts artifacts/demo

docker-build:
	docker build -t loganomaly .

docker-run:         ## demo dashboard on http://localhost:8501
	docker run --rm -p 8501:8501 loganomaly
