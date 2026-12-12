export OMP_NUM_THREADS := 1
export ASAN_OPTIONS := detect_leaks=1:halt_on_error=1:quarantine_size_mb=32
export UBSAN_OPTIONS := halt_on_error=1:print_stacktrace=1

PYTHON ?= python3
STRICT := -std=c11 -Wall -Wextra -Werror -Wpedantic -fno-tree-vectorize
SANITIZE := -O1 -g -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer -no-pie
SOURCES := native/engine.c native/verify.c
DEPS := $(SOURCES) native/engine.h native/kernels.inc Makefile

.PHONY: check bench generate clean

check: build/verify build/sanitized
	$(PYTHON) -I -B verify.py --native build/verify
	$(PYTHON) -I -O -B verify.py
	$(PYTHON) -I -B -W error verify.py --native build/sanitized
	./build/verify
	./build/sanitized

bench: build/verify
	./build/verify --bench

generate:
	$(PYTHON) -I -B -W error verify.py --generate

build/verify: $(DEPS) | build
	$(CC) $(STRICT) -O3 $(SOURCES) -o $@

build/sanitized: $(DEPS) | build
	$(CC) $(STRICT) $(SANITIZE) $(SOURCES) -o $@

build:
	mkdir -p $@

clean:
	rm -rf build
