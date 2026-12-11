VENV := .venv
PYTHON ?= python3.10
PY := $(abspath $(VENV))/bin/python
API_PORT ?= 8100
UI_PORT ?= 8600
# The UI finds the API here (overrides API_URL in .env, so the two ports always match).
export API_URL := http://localhost:$(API_PORT)

.PHONY: help install install-guardrails api ui run cli seed-products test

help:
	@echo "make install         Create .venv (Python 3.10) and install requirements"
	@echo "make install-guardrails   Add Presidio, NeMo Guardrails, Guardrails AI, Llama Guard"
	@echo "make api             Start the FastAPI backend   (backend/main.py, http://localhost:$(API_PORT)/docs)"
	@echo "make ui              Start the Streamlit UI      (frontend/app.py, http://localhost:$(UI_PORT))"
	@echo "make run             Start the API and the UI together (Ctrl+C stops both)"
	@echo "make cli             Run the RAG pipeline in the terminal (make cli Q=\"what is RAG?\")"
	@echo "make seed-products   Load the 200 sample products into MongoDB"
	@echo "make test            Run the tests (pytest; no API keys or network needed)"

install:
	test -d $(VENV) || $(PYTHON) -m venv $(VENV)
	$(PY) -m pip install --upgrade pip
	$(PY) -m pip install -r requirements.txt
	test -f .env || cp .env.example .env

install-guardrails:
	$(PY) -m pip install -r requirements-cross-encoder.txt -r requirements-guardrails.txt
	$(PY) -m spacy download en_core_web_md
	-ollama pull llama-guard3:1b

# backend/ is the import root: rag_pipeline, product_search, model_router, lang_smith and utils are its packages.
api:
	$(PY) -m uvicorn main:app --app-dir backend --reload --reload-dir backend --port $(API_PORT)

ui:
	$(PY) -m streamlit run frontend/app.py --server.port $(UI_PORT)

run:
	@trap 'kill 0' INT TERM EXIT; \
	$(PY) -m uvicorn main:app --app-dir backend --port $(API_PORT) & \
	$(PY) -m streamlit run frontend/app.py --server.port $(UI_PORT) & \
	wait

cli:
	cd backend && $(PY) -m rag_pipeline.main_rag $(Q)

seed-products:
	cd backend && $(PY) -m product_search.seed_products

test:
	$(PY) -m pip install -q -r requirements-dev.txt
	$(PY) -m pytest
