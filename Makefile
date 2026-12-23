# Thin wrapper around tasks.py (the primary runner; `make` is not installed on the Windows dev machine).
PY ?= python
SAMPLE ?=
ARGS = $(if $(SAMPLE),--sample $(SAMPLE),)

.PHONY: download data p1 p2 p3 p4 robust summary figures test all
download data p1 p2 p3 p4 robust summary test all:
	$(PY) tasks.py $@ $(ARGS)
figures: p1 p2 p3 p4
