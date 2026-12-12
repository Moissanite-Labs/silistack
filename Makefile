CC = gcc
PYTHON ?= python3
PY = $(PYTHON) -I -B
export CUDA_VISIBLE_DEVICES :=
export HF_HUB_OFFLINE := 1
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 1
export OMP_WAIT_POLICY := PASSIVE
export MALLOC_ARENA_MAX := 2
CFLAGS := -std=c11 -O3 -march=native -Wall -Wextra -Werror -fopenmp -fPIC
.NOTPARALLEL:
.PHONY: all inputs palette profiles fit validation freeze test native reports audit sums

all: build/batch.so build/sweep.so
	$(MAKE) -C native all
	$(MAKE) -C high
	$(MAKE) -C low kernels

build/batch.so: rotate.c
	mkdir -p build
	$(CC) $(CFLAGS) -ffp-contract=off -shared $< -o $@

build/sweep.so: fast.c
	mkdir -p build
	$(CC) $(CFLAGS) -ffast-math -shared $< -lm -o $@

inputs: all
	mkdir -p results
	$(PY) inputs.py

palette: inputs
	$(MAKE) -C low all
	$(MAKE) -C high fit check

profiles: all
	OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 $(PY) fisher.py
	$(PY) oracle.py
	$(PY) diagnostics.py

fit: all
	$(PY) adapt.py f235
	OPENBLAS_NUM_THREADS=2 $(PY) adapt.py f250 f275 f225 f205 d235 s235 s250 s275 s225 s205
	OPENBLAS_NUM_THREADS=2 $(PY) adapt.py o235 o250 o275 o225 o205
	OPENBLAS_NUM_THREADS=2 $(PY) adapt.py r225

validation: all
	OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=2 $(PY) protocol.py val f235
	$(PY) protocol.py val f250 f275 f225 f205 d235 s235 s250 s275 s225 s205
	$(PY) protocol.py val o235 o250 o275 o225 o205 p-tuned-64 p-small-32 q2k int2ws families r225
freeze:
	$(PY) protocol.py freeze
test: all
	$(PY) protocol.py test
native: all
	$(MAKE) -C native parity sanitize mutants bench audit
reports:
	$(PY) figure.py
	$(PY) report.py
audit:
	PYTHON=$(PYTHON) bash audit.sh
sums:
	git ls-files -z -- ':!SHA256SUMS' | LC_ALL=C sort -z | xargs -0 sha256sum > SHA256SUMS
	sha256sum --quiet -c SHA256SUMS
