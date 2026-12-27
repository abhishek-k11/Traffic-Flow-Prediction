.PHONY: install data test lint experiments train figures app serve docker track stream spark k8s

install:
	pip install -e ".[app,dev]"

data:
	python scripts/download_data.py

test:
	pytest -q

lint:
	ruff check .
	ruff format --check .

experiments:
	python scripts/bengaluru_experiments.py
	python scripts/delhi_experiments.py
	python scripts/delhi_graph.py
	python scripts/delhi_events.py
	python scripts/delhi_wide.py
	python scripts/delhi_spread.py
	python scripts/delhi_significance.py

train:
	python scripts/train.py --model stgraphnet
	python scripts/train.py --model stnet_nograph
	python scripts/train.py --model gru --epochs 12

figures:
	python scripts/evaluate.py
	python scripts/make_figures.py

app:
	streamlit run app.py

serve:
	uvicorn api:app

docker:
	docker build -t traffic-api .
	docker run --rm -p 8000:8000 traffic-api

track:
	python scripts/track_results.py
	mlflow ui --backend-store-uri sqlite:///mlflow.db

stream:
	docker compose up --build --detach
	docker compose logs --follow watch

spark:
	python scripts/download_data.py --only bengaluru --raw
	docker compose run --build --rm spark

k8s:
	docker build -t traffic-api:local .
	kubectl apply -f k8s/api.yaml
	kubectl rollout status deployment/traffic-api
