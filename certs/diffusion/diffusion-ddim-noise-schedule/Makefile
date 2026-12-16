export OMP_NUM_THREADS := 1
PYTHON ?= python3
STRICT := -std=c11 -Wall -Wextra -Werror -Wpedantic
SAN := -O1 -g -ffile-prefix-map=$(CURDIR)=. -fsanitize=address,undefined \
       -fno-omit-frame-pointer -fno-sanitize-recover=all -no-pie
SOURCES := native/verify.c native/simd.inc
DATA := data/ddim.jsonl data/ddpm.jsonl data/drift.jsonl data/terminal.jsonl

.PHONY: check integrity python native sanitize bench regenerate clean
.NOTPARALLEL:

check: integrity python sanitize bench
	@echo "make check PASS (OMP_NUM_THREADS=$(OMP_NUM_THREADS))"

integrity:
	@test "$(sort $(wildcard data/*.jsonl))" = "$(DATA)"
	sha256sum $(DATA) | cmp SHA256SUMS -
	sha256sum --strict -c SHA256SUMS

python:
	@set -e; for flags in '-I -B' '-I -O -B' '-I -B -W error'; do \
	    echo "$(PYTHON) $$flags"; \
	    $(PYTHON) $$flags scripts/generate.py --check; \
	    $(PYTHON) $$flags scripts/generate_drift.py --check; \
	    $(PYTHON) $$flags scripts/identities.py; \
	    $(PYTHON) $$flags scripts/verify.py; \
	    $(PYTHON) $$flags scripts/verify_drift.py; \
	done

build:
	mkdir -p build

build/verify: $(SOURCES) Makefile | build
	$(CC) $(STRICT) -O3 -fno-tree-vectorize native/verify.c -o $@

build/sanitize: $(SOURCES) Makefile | build
	$(CC) $(STRICT) $(SAN) native/verify.c -o $@

native: build/verify
	./build/verify

sanitize: build/sanitize
	ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1 ./build/sanitize

bench: build/verify
	./build/verify --bench

regenerate:
	$(PYTHON) -I -B scripts/generate.py
	$(PYTHON) -I -B scripts/generate_drift.py
	sha256sum $(DATA) > SHA256SUMS

clean:
	rm -f build/verify build/sanitize
	@if test -d build; then rmdir build; fi
