PY ?= python

.PHONY: data pilot tune sanity grid analyze app all test

data:    ; $(PY) run.py data
pilot:   ; $(PY) run.py pilot
tune:    ; $(PY) run.py tune
sanity:  ; $(PY) run.py sanity
grid:    ; $(PY) run.py grid
analyze: ; $(PY) run.py analyze
app:     ; $(PY) run.py app
test:    ; $(PY) -m pytest -q tests
all:     ; $(PY) run.py all
