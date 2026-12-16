SHELL := /bin/bash
.SHELLFLAGS := -e -o pipefail -c
CC ?= cc
PYTHON ?= python3
export OMP_NUM_THREADS := 1
export WEIGHTS := 0
export LC_ALL := C
STRICT := -std=c11 -O3 -Wall -Wextra -Werror
SAN := -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer -g -O1
NATIVE := csrc/kv.c csrc/kv.h
LIB := build/libkv.so

.PHONY: all verify check test parity native sanitize bench records regenerate adversarial integrity manifest clean
.NOTPARALLEL:
all check: verify
verify: integrity native sanitize parity

build:
	mkdir -p $@

$(LIB): $(NATIVE) | build
	$(CC) $(CPPFLAGS) $(CFLAGS) $(STRICT) -fPIC -shared csrc/kv.c -o $@

build/check: csrc/check.c $(NATIVE) | build
	$(CC) $(CPPFLAGS) $(CFLAGS) $(STRICT) csrc/kv.c $< -o $@

build/sanitized: csrc/check.c $(NATIVE) | build
	$(CC) $(CPPFLAGS) $(CFLAGS) $(STRICT) $(SAN) csrc/kv.c $< -o $@

build/bench: csrc/bench.c $(NATIVE) | build
	$(CC) $(CPPFLAGS) $(CFLAGS) $(STRICT) csrc/kv.c $< -o $@

native: build/check
	./build/check

sanitize: build/sanitized
	ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1 ./build/sanitized

bench: build/bench
	./build/bench

test: $(LIB)
	$(PYTHON) -I -B tests/run.py

parity: $(LIB)
	$(PYTHON) -I -B tests/run.py
	$(PYTHON) -I -O -B tests/run.py
	$(PYTHON) -I -B -W error tests/run.py

records:
	$(PYTHON) -I -B src/records.py

regenerate:
	$(PYTHON) -I -B src/records.py --write

adversarial:
	$(PYTHON) -I -B tests/adversarial.py

manifest:
	git ls-files -z -- . ':!SHA256SUMS' | xargs -0 sha256sum > SHA256SUMS

integrity:
	sha256sum --check --strict --quiet SHA256SUMS
	@if test -e .git; then \
		git ls-files | grep -vx SHA256SUMS | diff -u - <(cut -c 67- SHA256SUMS); \
	fi

clean:
	rm -rf build
