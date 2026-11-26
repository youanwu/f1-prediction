SHELL := /bin/bash
PY := python3
ROOT := $(CURDIR)
export PYTHONPATH := $(ROOT)/src

.PHONY: help setup data enrich features targets eda model linear all clean

help:
	@echo "make setup      install the package in editable mode"
	@echo "make data       fetch core results/laps/pit stops"
	@echo "make enrich     fetch OpenF1 practice/tyre/weather/race-control data"
	@echo "make features   build the driver-race feature matrix"
	@echo "make targets    regenerate the R1 target EDA"
	@echo "make eda        regenerate the feature EDA report"
	@echo "make model      run the pace + two-stage finish study"
	@echo "make linear     run the training-only feature ablation"
	@echo "make all        data + features + eda + model"

setup:
	$(PY) -m pip install --upgrade pip
	$(PY) -m pip install fastf1 pandas pyarrow duckdb PyYAML matplotlib scipy scikit-learn jupyter

data:
	$(PY) scripts/fetch_data.py --rounds 1-21

enrich:
	$(PY) scripts/fetch_data.py --rounds 1-21 --enrich

features:
	$(PY) scripts/build_features.py

targets:
	$(PY) scripts/run_target_eda.py

eda:
	$(PY) scripts/run_feature_eda.py

model:
	$(PY) scripts/run_model.py --study pace

linear:
	$(PY) scripts/run_model.py --study linear

all: data features targets eda model
