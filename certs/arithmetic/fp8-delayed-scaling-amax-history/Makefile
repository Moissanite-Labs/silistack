export OMP_NUM_THREADS := 1
export WEIGHTS := 0
PYTHON ?= python3
STRICT := -std=c11 -Wall -Wextra -Werror -Wpedantic -fno-tree-vectorize -ffp-contract=off
FAST := $(STRICT) -O3
SAN := $(STRICT) -O1 -g -fno-omit-frame-pointer -fno-sanitize-recover=all -fsanitize=address,undefined -no-pie
SOURCES := native/verify.c native/history.c native/quant.c
HEADERS := native/history.h native/quant.h
FILES := build/batch.bin build/history.bin
PY := $(PYTHON) -I -B -W error

.PHONY: all check oracle native invalid mutations bench regenerate clean fixtures
all: build/verify build/sanitize

build:
	mkdir -p $@

build/verify: $(SOURCES) $(HEADERS) Makefile | build
	$(CC) $(FAST) $(SOURCES) -o $@

build/sanitize: $(SOURCES) $(HEADERS) Makefile | build
	$(CC) $(SAN) $(SOURCES) -o $@

oracle:
	$(PYTHON) -I -B oracle.py
	$(PYTHON) -I -O -B oracle.py
	$(PY) oracle.py
	sha256sum -c SHA256SUMS

fixtures: | build
	$(PY) tests/regenerate.py --fixtures

native: all fixtures
	build/verify $(FILES)
	build/sanitize $(FILES)

invalid: all fixtures
	$(PY) tests/invalid.py build/verify build/sanitize

mutations: fixtures
	$(PY) tests/mutate_oracle.py
	$(PY) tests/mutate_native.py optimised $(CC) $(FAST)
	$(PY) tests/mutate_native.py sanitised $(CC) $(SAN)

bench: build/verify fixtures
	build/verify $(FILES) --bench

# Keep the timing run separate from compilation, even under parallel builds.
check: oracle native invalid mutations
	build/verify $(FILES) --bench

regenerate:
	$(PY) tests/regenerate.py

clean:
	$(PY) -c 'from pathlib import Path; [Path(p).unlink(missing_ok=True) for p in "build/verify build/sanitize $(FILES)".split()]'
