.PHONY: help setup up down seed train experiment run-api test clean logs

SHELL := /bin/bash
PYTHON ?= python3.11
VENV := backend/venv/bin

help:
	@echo "setup | up | seed | train | experiment | run-api | test | logs | down | clean"

setup:
	@test -f .env || cp .env.example .env
	@test -d backend/venv || $(PYTHON) -m venv backend/venv
	$(VENV)/pip install --upgrade pip
	$(VENV)/pip install -r backend/requirements.txt
	$(VENV)/python -c "from backend.app.data.ingest import fetch_telco_dataset; fetch_telco_dataset()"
	$(VENV)/python -c "from backend.app.data.playbooks_seed import _load_embedding_model as load; load()"

up:
	docker compose up -d --wait

down:
	docker compose down

seed:
	$(VENV)/python -m backend.app.data.ingest
	$(VENV)/python -m backend.app.data.playbooks_seed

train:
	$(VENV)/python -m backend.app.ml.train_benchmark

experiment:
	$(VENV)/python -m backend.app.experiments.run

run-api:
	$(VENV)/uvicorn backend.app.main:app --host 0.0.0.0 --port 8000 --reload

test:
	$(VENV)/python -m pytest -q backend/tests

logs:
	docker compose logs -f

clean:
	docker compose down -v
	rm -rf backend/venv backend/artifacts data/raw
