PYTHON ?= python
export PYTHONPATH := src

.PHONY: setup data all test lint type quality serve api report notebooks clean

setup:
	$(PYTHON) -m pip install -r requirements.lock
	$(PYTHON) -m pip install --no-deps -e .

data:
	$(PYTHON) data/download.py

all: data
	$(PYTHON) -m recsys.cli run
	$(PYTHON) -m recsys.cli quality
	$(PYTHON) -m recsys.cli report

test:
	$(PYTHON) -m pytest --cov=recsys.data --cov=recsys.models --cov=recsys.evaluation --cov=recsys.features --cov-report=term-missing

lint:
	$(PYTHON) -m ruff check src tests app data

type:
	$(PYTHON) -m mypy src/recsys

quality:
	$(PYTHON) -m recsys.cli quality
	$(PYTHON) -m recsys.cli report

serve:
	$(PYTHON) -m streamlit run app/streamlit_app.py --server.address 0.0.0.0 --server.port 8501

api:
	$(PYTHON) -m uvicorn recsys.api:app --host 0.0.0.0 --port 8000

report:
	$(PYTHON) -m recsys.cli report

notebooks:
	$(PYTHON) -m jupyter nbconvert --to notebook --execute --inplace notebooks/01_eda.ipynb notebooks/02_results.ipynb --ExecutePreprocessor.timeout=300 --ExecutePreprocessor.kernel_name=python3

clean:
	rm -rf .pytest_cache .mypy_cache .ruff_cache .coverage htmlcov
