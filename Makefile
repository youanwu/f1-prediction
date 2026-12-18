SHELL := /bin/bash
PY := python3
ROOT := $(CURDIR)
export PYTHONPATH := $(ROOT)/src

.PHONY: help setup data feature features targets eda model linear walk-forward report all

help:
	@echo "make setup      install Python dependencies"
	@echo "make data       download raw FastF1 race/qualifying CSVs"
	@echo "make features   build the model inputs from saved lap summaries and results"
	@echo "make targets    plot race pace and finishing position in Australia"
	@echo "make eda        plot the inputs across the season"
	@echo "make model      estimate race pace and finishing position"
	@echo "make linear     check what happens when one input is left out"
	@echo "make walk-forward  train only on earlier races"
	@echo "make report     rebuild the README's forecasts and team comparisons"
	@echo "make all        targets + eda + model"

setup:
	$(PY) -m pip install --upgrade pip
	$(PY) -m pip install fastf1 pandas PyYAML matplotlib scipy scikit-learn jupyter

data:
	$(PY) scripts/fetch_data.py --rounds 1-21

feature: features

features:
	$(PY) -m f1predict.features.build

targets:
	$(PY) scripts/run_target_eda.py

eda:
	$(PY) scripts/run_feature_eda.py

model:
	$(PY) scripts/run_model.py --study pace

linear:
	$(PY) scripts/run_model.py --study linear

walk-forward:
	$(PY) scripts/run_walk_forward.py

report: walk-forward

all: targets eda model
