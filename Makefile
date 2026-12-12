SHELL := /bin/bash
.NOTPARALLEL:
export OMP_NUM_THREADS := 1
export WEIGHTS := 0
PYTHON ?= python3
STRICT := -std=c11 -Wall -Wextra -Werror
OPT := $(STRICT) -O3 -fno-tree-vectorize
SAN := $(STRICT) -O1 -g -fno-omit-frame-pointer -no-pie \
       -fsanitize=address,undefined -fno-sanitize-recover=all
NATIVE := csrc/kernel.c csrc/check.c
HEADERS := csrc/kernel.h

.PHONY: all check test verify parity native bench sanitize regenerate hashes manifest clean
all: check

build:
	mkdir -p $@

build/libtp.so: csrc/kernel.c $(HEADERS) Makefile | build
	$(CC) $(OPT) -fPIC -shared $< -o $@

build/native: $(NATIVE) $(HEADERS) Makefile | build
	$(CC) $(OPT) $(NATIVE) -o $@

build/sanitized: $(NATIVE) $(HEADERS) Makefile | build
	$(CC) $(SAN) $(NATIVE) -o $@

native: build/native build/libtp.so
	./build/native

verify:
	$(PYTHON) -I -B verify.py

parity: native
	@set -eu; for mode in '-I -B' '-I -O -B' '-I -B -W error'; do \
	    echo "$(PYTHON) $$mode"; \
	    $(PYTHON) $$mode verify.py; \
	    $(PYTHON) $$mode src/native.py; \
	    $(PYTHON) $$mode -m unittest discover -s tests; \
	done

test: parity
check: hashes parity sanitize

sanitize: build/sanitized
	ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 ./build/sanitized

bench: build/native
	./build/native bench

regenerate:
	$(PYTHON) -I -B verify.py --write

hashes:
	sha256sum --check --strict SHA256SUMS
	@if git rev-parse --is-inside-work-tree >/dev/null 2>&1; then \
	    git ls-files -- ':!SHA256SUMS' | diff -u - <(cut -c67- SHA256SUMS); \
	fi

manifest:
	git ls-files -z -- ':!SHA256SUMS' | xargs -0 sha256sum > SHA256SUMS

clean:
	rm -rf build
