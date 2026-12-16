export OMP_NUM_THREADS := 1
export LC_ALL := C
export ASAN_OPTIONS := detect_leaks=1:halt_on_error=1
export UBSAN_OPTIONS := halt_on_error=1:print_stacktrace=1

PYTHON ?= python3
STRICT := -std=c11 -Wall -Wextra -Werror -Wpedantic
SANITIZE := -O1 -g -fsanitize=address,undefined -fno-sanitize-recover=all \
            -fno-omit-frame-pointer -fno-pie -no-pie
SOURCES := native/engine.c native/check.c native/bench.c
DATA := data/envelope.jsonl data/moving.jsonl data/needle.jsonl data/rounding.jsonl data/sink.jsonl data/stationary.jsonl

.PHONY: check reproduce regenerate sanitize bench clean

check: reproduce build/verifier build/sanitized
	$(PYTHON) -I -B verify.py
	$(PYTHON) -I -O -B verify.py
	$(PYTHON) -I -B -W error verify.py
	build/verifier
	$(PYTHON) -I -B crosscheck.py build/verifier
	$(PYTHON) -I -O -B crosscheck.py build/verifier
	$(PYTHON) -I -B -W error crosscheck.py build/verifier
	$(MAKE) --no-print-directory sanitize
	$(MAKE) --no-print-directory bench

reproduce:
	sha256sum -c SHA256SUMS
	@set -eu; tmp=$$(mktemp -d); \
	trap 'rm -f "$$tmp"/*.jsonl; rmdir "$$tmp"' EXIT; \
	for flags in '-I -B' '-I -O -B' '-I -B -W error'; do \
		echo "Reproducing certificates with $(PYTHON) $$flags"; \
		$(PYTHON) $$flags generate_geometry.py "$$tmp"; \
		$(PYTHON) $$flags generate_scores.py "$$tmp"; \
		diff -r data "$$tmp"; \
		rm -f "$$tmp"/*.jsonl; \
	done

regenerate:
	$(PYTHON) -I -B -W error generate_geometry.py data
	$(PYTHON) -I -B -W error generate_scores.py data
	sha256sum $(DATA) > SHA256SUMS

sanitize: build/sanitized
	build/sanitized
	$(PYTHON) -I -B -W error crosscheck.py build/sanitized

bench: build/verifier
	build/verifier --bench

build/verifier: $(SOURCES) native/engine.h Makefile | build
	$(CC) $(STRICT) -O3 -fno-tree-vectorize $(SOURCES) -o $@

build/sanitized: $(SOURCES) native/engine.h Makefile | build
	$(CC) $(STRICT) $(SANITIZE) $(SOURCES) -o $@

build:
	mkdir -p $@

clean:
	rm -f build/verifier build/sanitized
	@if test -d build; then rmdir build; fi
