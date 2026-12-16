export OMP_NUM_THREADS := 1
PYTHON ?= python3
STRICT := -std=c11 -Wall -Wextra -Werror -Wpedantic -ffp-contract=off
OPT := -O3 -fno-tree-vectorize
SAN := -O1 -g -fno-omit-frame-pointer -fno-sanitize-recover=all -fsanitize=address,undefined -no-pie
SRC := $(wildcard native/*.c)
HEADERS := $(wildcard native/*.h)
CHECKERS := verify.py verify_native.py verify_witnesses.py

.PHONY: check integrity python native sanitize bench regenerate clean
.NOTPARALLEL:

check: python native sanitize

integrity:
	sha256sum --strict --check SHA256SUMS
	@sha256sum data/*.jsonl | cmp - SHA256SUMS

python: integrity
	@set -eu; tmp=$$(mktemp -d); trap 'rm -f -- "$${tmp:?}"/*.jsonl; rmdir -- "$$tmp"' EXIT; \
	for flags in '-I -B' '-I -O -B' '-I -B -W error'; do \
	    echo "$(PYTHON) $$flags"; \
	    for producer in generate.py generate_witnesses.py; do \
	        $(PYTHON) $$flags $$producer "$$tmp"; \
	    done; \
	    diff -r data "$$tmp"; \
	    for checker in $(CHECKERS); do $(PYTHON) $$flags $$checker; done; \
	    rm "$$tmp"/*.jsonl; \
	done

build:
	mkdir -p build

build/engine: $(SRC) $(HEADERS) Makefile | build
	$(CC) $(STRICT) $(OPT) $(SRC) -o $@

build/sanitize: $(SRC) $(HEADERS) Makefile | build
	$(CC) $(STRICT) $(SAN) $(SRC) -o $@

native: build/engine
	./build/engine data/native.jsonl

sanitize: build/sanitize
	ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1 ./build/sanitize data/native.jsonl

bench: build/engine
	./build/engine data/native.jsonl --bench

regenerate:
	$(PYTHON) -I -B -W error generate.py
	$(PYTHON) -I -B -W error generate_witnesses.py
	sha256sum data/*.jsonl > SHA256SUMS

clean:
	rm -rf build
