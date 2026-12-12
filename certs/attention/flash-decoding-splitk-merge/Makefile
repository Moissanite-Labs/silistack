export OMP_NUM_THREADS := 1
export LC_ALL := C
PYTHON ?= python3
STRICT = -std=c11 -Wall -Wextra -Werror -Wpedantic -fno-fast-math -ffp-contract=off
SOURCES = native/main.c native/merge.c native/geometry.c
SAN = -fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all
DATA = data/geometry.jsonl data/merge.jsonl data/obstructions.jsonl

.PHONY: check python integrity regenerate bench sanitize clean
.NOTPARALLEL:

check: integrity python sanitize bench

integrity:
	sha256sum -c SHA256SUMS
	@sha256sum $(DATA) | cmp SHA256SUMS -
	@set -eu; tmp=$$(mktemp -d); \
	    trap 'rm -f -- "$$tmp/certs/generate.py" "$$tmp/certs/merge.py" "$$tmp"/data/*.jsonl; rmdir "$$tmp/certs" "$$tmp/data" "$$tmp"' EXIT; \
	    mkdir "$$tmp/certs" "$$tmp/data"; \
	    cp certs/generate.py certs/merge.py "$$tmp/certs/"; \
	    $(PYTHON) -I -B -W error "$$tmp/certs/generate.py"; \
	    $(PYTHON) -I -B -W error "$$tmp/certs/merge.py" --generate; \
	    for file in $(DATA); do cmp "$$file" "$$tmp/$$file"; done; \
	    echo "regeneration byte-identical"

regenerate:
	$(PYTHON) -I -B -W error certs/generate.py
	$(PYTHON) -I -B -W error certs/merge.py --generate
	sha256sum $(DATA) > SHA256SUMS

python:
	@set -eu; for flags in "-I -B" "-I -O -B" "-I -B -W error"; do \
	    echo "$(PYTHON) $$flags"; \
	    for script in certs/merge.py certs/systems.py certs/obstructions.py; do \
	        $(PYTHON) $$flags "$$script"; \
	    done; \
	done

build:
	mkdir -p $@

build/check: $(SOURCES) native/engine.h Makefile | build
	$(CC) $(CFLAGS) $(STRICT) -O3 -fno-tree-vectorize $(SOURCES) -o $@ -lm

build/sanitize: $(SOURCES) native/engine.h Makefile | build
	$(CC) $(CFLAGS) $(STRICT) -O1 -g $(SAN) $(SOURCES) -o $@ -lm

sanitize: build/sanitize
	ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1 ./build/sanitize

bench: build/check
	./build/check --bench

clean:
	rm -f build/check build/sanitize
	@if test -d build; then rmdir build; fi
