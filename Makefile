# --- Configuração ----------------------------------------------------------
PYTHON := python
RUN := uv run python src/main.py    # 'src' vira raiz do path ao rodar o script
# SAMPLE=all rotula o corpus inteiro; SAMPLE=<N> rotula uma amostra de N tweets (vale para
# label-hf-secondary, label-hf-extra, label-gold-openai e label-gold-unb; vazio = labeling.yaml).
LABEL_SAMPLE_ARG := $(if $(SAMPLE),--label-sample-size $(SAMPLE),)

# PYTHONHASHSEED precisa ser exportado ANTES do interpretador iniciar: definido
# dentro do processo, não afeta a ordem de iteração de conjuntos já criada.
export PYTHONHASHSEED := 42

.DEFAULT_GOAL := help
.PHONY: help init venv install install-all \
	install-labeling install-collect install-nlp install-viz install-dvc install-app install-exploratory spacy-model nltk-data ollama \
	update lock export \
	lint typecheck security deadcode complexity docstrings modernize quality \
	test test-ci install-ci smoke test-all coverage hooks pre-commit update-hooks release docs docs-serve docs-deploy profile clean cache jupyter notebook add remove tree \
	clean-gold clean-reports clean-outputs clean-notebooks \
	ingest preprocess rank-bronze preprocess-selected label label-hf label-hf-secondary label-hf-extra label-openai compare consensus hypotheses features \
	classical deep transformer llm evaluate report all \
	patterns diagnostics human-sample human-eval reconstruction install-hypothesaes diag-dry-run diag-hypotheses diag-validate diag-compare gate-figure diag-prompt-v2 diag-all \
	mlflow app \
	docker-build docker-up docker-down docker-ollama \
	dvc-repro dvc-dag dvc-push dvc-pull \

help:  ## Lista os alvos disponíveis
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | \
		awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-14s\033[0m %s\n", $$1, $$2}'

init:  ## Inicializa o projeto (instala dependências + hooks)
	$(MAKE) install
	$(MAKE) hooks

venv:  ## Cria o ambiente virtual (requer: uv)
	uv venv

install:  ## Instala dependências (runtime + dev)
	uv sync --dev

install-all:  ## Instala tudo (todos os extras + dev)
	uv sync --all-extras --dev

install-labeling:  ## Instala os extras da rotulagem (PyTorch + Transformers + Accelerate + cliente OpenAI)
	uv sync --extra labeling --dev

install-collect:  ## Instala os extras de coleta (twscrape)
	uv sync --extra collect --dev

install-nlp:  ## Instala os extras de PLN (spaCy + nltk), baixa o modelo pt-BR e o corpus de stopwords
	uv sync --extra nlp --dev
	$(MAKE) spacy-model
	$(MAKE) nltk-data

spacy-model:  ## Baixa o modelo do spaCy para português (habilita a lematização)
	uv run python -m spacy download pt_core_news_sm

nltk-data:  ## Baixa o corpus de stopwords do nltk (enriquece a lista curada em pt-BR)
	uv run python -m nltk.downloader stopwords

ollama:  ## Baixa o modelo llama3.2 para uso local via Ollama (requer: make install-hypothesaes)
	ollama pull llama3.2:1b

install-viz:  ## Instala os extras de visualização (wordcloud, networkx, umap-learn)
	uv sync --extra viz --dev

install-dvc:  ## Instala o extra de versionamento de dados/modelos (DVC)
	uv sync --extra dvc --dev

install-app:  ## Instala os extras do dashboard (Streamlit + Plotly)
	uv sync --extra app --dev

install-exploratory:  ## Instala o extra exploratório (LightGBM)
	uv sync --extra exploratory --dev

update:  ## Atualiza todas as dependências e sincroniza
	uv lock --upgrade
	uv sync --all-groups

lock:  ## Gera/atualiza o uv.lock
	uv lock

export:  ## Exporta requirements.txt (para quem usa pip)
	uv export --no-hashes -o requirements.txt

# --- Qualidade -------------------------------------------------------------
lint: ## Lint com ruff (Format + Check)
	uv run ruff format .
	uv run ruff check --fix .

typecheck:  ## Type checking estático (basedPyright)
	uv run basedpyright

security:  ## Análise de segurança (bandit + pip-audit)
	uv run bandit -r src -c pyproject.toml
	uv run pip-audit --ignore-vuln CVE-2026-137940 --ignore-vuln PYSEC-2026-2447 --ignore-vuln PYSEC-2026-3552 --ignore-vuln PYSEC-2026-3447 --ignore-vuln PYSEC-2026-3740

deadcode:  ## Detecta código morto (vulture)
	uv run vulture src

complexity:  ## Limites de complexidade (xenon)
	uv run xenon --max-absolute B --max-modules A --max-average A src

docstrings:  ## Cobertura de docstrings (interrogate)
	uv run interrogate -v src

modernize:  ## Detecta código redundante (refurb)
	uv run refurb src

quality: lint typecheck security deadcode complexity docstrings modernize   ## Roda toda a suíte de qualidade (espelha o CI)

check: quality test  ## Roda tudo o que o CI roda (qualidade + testes)

# --- Testes ----------------------------------------------------------------
test:  ## Roda os testes com cobertura (sem extras: módulos com torch/openai são pulados e o fail_under de 80% pode falhar)
	uv run pytest -m "not slow"

install-ci:  ## Instala o ambiente de testes do CI (dev + PyTorch CPU + clientes LLM), espelhando tests.yml
	uv sync --dev
	uv pip install torch --index-url https://download.pytorch.org/whl/cpu
	uv pip install "openai>=3.8.0" "tiktoken>=0.14.0" "ollama>=0.3"

test-ci:  ## Roda os testes como no CI (usa o ambiente de install-ci; atinge o fail_under de 80%)
	uv run --no-sync pytest -m "not slow"

smoke:  ## Roda apenas os smoke tests
	uv run pytest -m smoke -q

test-all:  ## Roda a suíte completa, inclusive os testes lentos
	uv run pytest

coverage:  ## Gera o relatório de cobertura em HTML
	uv run pytest -m "not slow" --cov-report=html
	@echo "Relatório disponível em htmlcov/index.html"

hooks:  ## Instala os hooks do pre-commit
	uv run pre-commit install
	uv run pre-commit install --hook-type commit-msg
	uv run detect-secrets scan > .secrets.baseline

pre-commit:  ## Roda todos os hooks do pre-commit em todos os arquivos
	uv run pre-commit run --all-files

update-hooks: export PYTHONUTF8 := 1
update-hooks:  ## Atualiza os hooks do pre-commit
	uv run pre-commit autoupdate

release:  ## Cria uma nova release (versão + changelog + tag)
	uv run cz bump --changelog

# --- Limpeza de saídas do pipeline ------------------------------------------
clean-gold:  ## Remove os dados da camada gold (derivados; bronze nunca é apagado)
	rm -rf data/gold/*.parquet

clean-reports:  ## Remove os relatórios gerados (pastas por modelo + comparação)
	find reports -mindepth 1 -maxdepth 1 -type d -exec rm -rf {} +

clean-outputs: clean-gold clean-reports  ## Remove todas as saídas do pipeline

clean-notebooks:  ## Remove os notebooks com células vazias
	uv run nbstripout notebooks

# --- Documentação ----------------------------------------------------------
docs:  ## Constrói a documentação (modo estrito)
	uv run mkdocs build --strict

docs-serve:  ## Servidor local da documentação
	uv run mkdocs serve

docs-deploy:  ## Publica a documentação no GitHub Pages
	uv run mkdocs gh-deploy --force

# --- Utilitários -----------------------------------------------------------
profile:  ## Exemplo de profiling com scalene (ajuste o alvo)
	uv run scalene src/main.py

clean:  ## Remove caches e artefatos temporários
	rm -rf .pytest_cache .ruff_cache .mypy_cache htmlcov coverage.xml site
	find . -type d -name __pycache__ -exec rm -rf {} +

cache:  ## Limpa o cache do uv
	uv cache clean

# --- Jupyter ----------------------------------------------------------------
jupyter:  ## Abre o JupyterLab
	uv run jupyter lab

notebook:  ## Abre o Jupyter Notebook clássico
	uv run jupyter notebook

# --- Gerenciamento de pacotes -----------------------------------------------
add:  ## Adiciona uma dependência (make add PKG=nome)
	uv add $(PKG)

remove:  ## Remove uma dependência (make remove PKG=nome)
	uv remove $(PKG)

tree:  ## Mostra a árvore de dependências
	uv tree

# --- Pipeline ---------------------------------------------------------------
# Cada alvo executa uma etapa isolada; o acoplamento entre elas é o sistema de
# arquivos, então qualquer etapa pode ser reexecutada sem repetir as anteriores.
# Ordem de `make all`: ingest -> preprocess -> label -> compare -> hypotheses ->
# features -> classical -> deep -> transformer -> llm -> evaluate -> report.
# Ver `uv run python src/main.py --help` para a lista completa de opções.

ingest:  ## [1] Coleta de dados (requer SCRAPE_FUNC=modulo:funcao QUERIES="q1 q2")
	$(RUN) --stage ingestion --scrape-func $(SCRAPE_FUNC) --queries $(QUERIES)

preprocess:  ## [2] Pré-processa (limpa e normaliza) o corpus bruto
	$(RUN) --stage preprocessing

rank-bronze:  ## [2a] Perfila e ranqueia os Parquets de data/bronze (gera data/silver/bronze_catalog.parquet)
	uv run python scripts/rank_bronze_files.py

preprocess-selected:  ## [2b] Pré-processa só os arquivos selecionados pelo catálogo (make rank-bronze antes)
	$(RUN) --stage preprocessing --use-bronze-catalog

label:  ## [3] Rotula com as três fontes: tweets_data_huggingface (todos) + gold_openai e gold_unb (amostra) (requer: make install-labeling)
	$(RUN) --stage labeling --label-source all

label-hf:  ## [3] Rotula TODOS os tweets com o modelo do Hugging Face (base tweets_data_huggingface; retoma do checkpoint)
	$(RUN) --stage labeling --label-source huggingface

label-hf-secondary:  ## [3] Rotula a amostra do labeling.yaml ou SAMPLE=all|N com o 2º modelo do Hugging Face (pysentimiento; retoma do checkpoint)
	$(RUN) --stage labeling --label-source huggingface_secondary $(LABEL_SAMPLE_ARG)

label-hf-extra:  ## [3] Rotula a amostra do labeling.yaml ou SAMPLE=all|N com os modelos adicionais do Hugging Face (labeling.yaml -> huggingface_extra; retoma do checkpoint)
	$(RUN) --stage labeling --label-source huggingface_extra $(LABEL_SAMPLE_ARG)

label-gold-openai:  ## [3] Gold set da amostra via API com gpt-6-luna, effort low (requer OPENAI_BASE_URL/OPENAI_KEY no .env; retoma do checkpoint)
	$(RUN) --stage labeling --label-source gold_openai $(LABEL_SAMPLE_ARG)

label-gold-unb:  ## [3] Gold set da amostra via API com UnB-Llama-3.3-70B-Instruct (requer OPENAI_BASE_URL/OPENAI_KEY no .env; retoma do checkpoint)
	$(RUN) --stage labeling --label-source gold_unb $(LABEL_SAMPLE_ARG)

consensus:  ## [4] Consenso entre os modelos do Hugging Face e os gold sets (votos, Kappa de Fleiss, tweets em disputa)
	$(RUN) --stage label_consensus

compare:  ## [4] Compara o Hugging Face com cada gold set (concordância, Kappa, divergências; tabelas e gráficos)
	$(RUN) --stage comparative_evaluation

hypotheses:  ## [5] Gera as hipóteses HypotheSAEs (requer: make install-hypothesaes; MODE=disagreement|patterns|diagnostics)
	$(RUN) --stage hypotheses --hypotheses-mode $(or $(MODE),disagreement) $(EXTRA_ARGS)

features:  ## [6] Split treino/validação/teste e extração de features (TF-IDF)
	$(RUN) --stage features

classical:  ## [7] Treina Baseline (dummy) + ML tradicional (NB, LR, SVM, RF, XGBoost)
	$(RUN) --stage training_classical

deep:  ## [8] Treina os modelos de Deep Learning (LSTM, CNN)
	$(RUN) --stage training_deep_learning

transformer:  ## [9] Faz o fine-tuning dos Transformers (BERTimbau, RoBERTa, DistilBERT)
	$(RUN) --stage training_transformer

llm:  ## [10] Prepara e valida os LLMs open-source via Ollama (requer: make install-hypothesaes e Ollama ativo)
	$(RUN) --stage training_llm

evaluate:  ## [11] Avalia no teste (métricas com IC, McNemar) e roda a ablação (EXTRA_ARGS=--skip-ablation dispensa)
	$(RUN) --stage evaluate $(EXTRA_ARGS)

report:  ## [12] Gera figuras, tabelas, Model Cards e Datasheet
	$(RUN) --stage report

all:  ## Executa o workflow completo, na ordem configurada em configs/config.yaml (EXTRA_ARGS=--skip-hypotheses dispensa o HypotheSAEs)
	$(RUN) --stage all $(EXTRA_ARGS)

# --- Camada de diagnóstico HypotheSAEs (opt-in, fora de `make all`) -----------
# 'diagnostics' vive em src/, que não está no sys.path do venv: exporta PYTHONPATH=src.
# `export` do Make (em vez do prefixo inline `VAR=x cmd`) funciona também em cmd/PowerShell.
export PYTHONPATH := src
DIAG := uv run python -m diagnostics
TARGET ?= disagreement
GOLD ?= gold_openai
DIAG_TARGETS ?= uncertainty   # alvos percorridos por `make diag-all` (disagreement/gold_error exigem CORPUS=...)
V2_TARGETS ?= uncertainty     # alvos cujas hipóteses sobreviventes alimentam o prompts/v2.md

patterns:  ## Hipóteses sobre padrões/inconsistências nos rótulos de baixa confiança (HypotheSAEs, modo patterns)
	$(RUN) --stage hypotheses --hypotheses-mode patterns

diagnostics:  ## Camada de diagnóstico via main.py (STEP=hypotheses|validation|comparison, TARGET=..., CORPUS=... obrigatório p/ gold_error, DRY_RUN=--dry-run)
	$(RUN) --stage hypotheses --hypotheses-mode diagnostics --diagnostics-step $(or $(STEP),hypotheses) --diagnostics-target $(TARGET) --diagnostics-gold $(GOLD) $(if $(CORPUS),--diagnostics-corpus $(CORPUS)) $(DRY_RUN)

install-hypothesaes:  ## Instala os extras do HypotheSAEs (torch + sentence-transformers + openai + ollama)
	uv sync --extra hypothesaes --dev

diag-dry-run:  ## Estima chamadas/custo do alvo (TARGET=...; disagreement exige CORPUS=reports/tables/<par>/corpus_diagnostico.parquet), sem rede
	$(DIAG).hypotheses --target $(TARGET) $(if $(CORPUS),--corpus $(CORPUS)) --dry-run

diag-hypotheses:  ## Gate de sanidade + hipóteses HypotheSAEs para o alvo (TARGET=...; CORPUS=... opcional)
	$(DIAG).hypotheses --target $(TARGET) $(if $(CORPUS),--corpus $(CORPUS))

diag-validate:  ## Valida as hipóteses no holdout (Bonferroni) e gera reports/tables/para_rotular.csv (CORPUS=... igual ao diag-hypotheses)
	$(DIAG).validation --target $(TARGET) $(if $(CORPUS),--corpus $(CORPUS))

diag-compare:  ## Compara os prompts v1 e v2 no gold (GOLD=gold_openai|gold_unb)
	$(DIAG).comparison --gold $(GOLD)

diag-prompt-v2:  ## Gera prompts/v2.md das hipóteses sobreviventes (V2_TARGETS=...; DRY_RUN=--dry-run só mostra; RULES=<arquivo> usa regras revisadas; OVERWRITE=1 sobrescreve)
	uv run python scripts/generate_prompt_v2.py --targets $(V2_TARGETS) $(DRY_RUN) $(if $(RULES),--rules-file $(RULES)) $(if $(OVERWRITE),--overwrite)

diag-all:  ## Pipeline do diagnóstico na ordem: hypotheses (pares) -> diag-hypotheses -> diag-validate por alvo (DIAG_TARGETS=...) -> gate-figure. Não gera o v2 (exige rotulagem humana antes)
	$(MAKE) hypotheses MODE=disagreement
	@for target in $(DIAG_TARGETS); do \
		$(MAKE) diag-hypotheses TARGET=$$target || exit 1; \
		$(MAKE) diag-validate TARGET=$$target || exit 1; \
	done
	$(MAKE) gate-figure

gate-figure:  ## Figura-resumo do gate de sanidade (todos os pares modelo x gold) a partir dos resumos de diag-hypotheses
	$(DIAG).gate_figure

human-sample:  ## Gera o CSV da validação humana (n=500, estratificado por confiança; requer DIAGNOSTICS_SAMPLE_SALT no .env)
	$(DIAG).human_validation prepare

human-eval:  ## Avalia os rotuladores contra o CSV preenchido (concordância ponderada, Kappa, F1, IC 95%)
	$(DIAG).human_validation evaluate

reconstruction:  ## Erro de reconstrução do autoencoder (p95) + UMAP do espaço latente (requer: make install-hypothesaes install-viz)
	$(DIAG).reconstruction

# --- Serviços auxiliares ----------------------------------------------------
mlflow:  ## Sobe a interface do MLflow para inspecionar os experimentos
	uv run mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db

app:  ## Sobe o dashboard Streamlit de resultados (requer: make install-app)
	uv run streamlit run app/dashboard.py

# --- Docker ------------------------------------------------------------------
docker-build:  ## Constrói a imagem Docker do pipeline
	docker build -t sentimento-ptbr-llm .

docker-up:  ## Sobe o servidor MLflow via docker compose (http://localhost:5000)
	docker compose up -d mlflow

docker-ollama:  ## Sobe o servidor Ollama via docker compose (perfil "llm")
	docker compose --profile llm up -d ollama

docker-down:  ## Derruba os serviços do docker compose
	docker compose down

# --- DVC (requer: make install-dvc) -------------------------------------------
dvc-repro:  ## Reexecuta o DAG (dvc.yaml), pulando estágios sem mudança em deps/params
	uv run dvc repro

dvc-dag:  ## Mostra o grafo de dependências dos estágios (dvc.yaml)
	uv run dvc dag

dvc-push:  ## Envia dados/modelos versionados para o remote configurado em .dvc/config
	uv run dvc push

dvc-pull:  ## Baixa dados/modelos versionados do remote configurado em .dvc/config
	uv run dvc pull
