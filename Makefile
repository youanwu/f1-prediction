SHELL := /bin/bash
PY := python3
ROOT := $(CURDIR)
export PYTHONPATH := $(ROOT)/src

.PHONY: help setup data targets eda model linear all clean

help:
	@echo "make setup      install Python dependencies"
	@echo "make data       download raw FastF1 race/qualifying CSVs"
	@echo "make targets    regenerate the R1 target EDA"
	@echo "make eda        regenerate the feature EDA report"
	@echo "make model      run the pace + two-stage finish study"
	@echo "make linear     run the training-only feature ablation"
	@echo "make all        targets + eda + model"

setup:
	$(PY) -m pip install --upgrade pip
	$(PY) -m pip install fastf1 pandas PyYAML matplotlib scipy scikit-learn jupyter

data:
	$(PY) scripts/fetch_data.py --rounds 1-21

targets:
	$(PY) scripts/run_target_eda.py

eda:
	$(PY) scripts/run_feature_eda.py

model:
	$(PY) scripts/run_model.py --study pace

linear:
	$(PY) scripts/run_model.py --study linear

all: targets eda model
