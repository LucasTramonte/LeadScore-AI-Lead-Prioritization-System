.PHONY: figure install train api dashboard test lint evaluate report docker
install: ; pip install -r requirements-dev.txt
train: ; python train_model.py
api: ; python -m src.api.main
dashboard: ; streamlit run app/streamlit_app.py
test: ; pytest
lint: ; ruff check .
evaluate: ; python scripts/evaluate.py
report: ; python scripts/build_report.py
figure: ; python scripts/make_overview_figure.py
docker: ; docker compose up --build
