export OMP_NUM_THREADS := 1
PYTHON ?= python3
STRICT := -std=c11 -Wall -Wextra -Werror -Wpedantic
SAN := -O1 -g -fno-omit-frame-pointer -fsanitize=address,undefined -fno-sanitize-recover=all -no-pie
SOURCES := native/engine.c native/main.c
HEADERS := native/engine.h native/vector.inc

.PHONY: check replay python native sanitize bench regen clean
.NOTPARALLEL:
check: replay python sanitize bench

build:
	mkdir -p $@

build/verifier: $(SOURCES) $(HEADERS) Makefile | build
	$(CC) $(STRICT) -O3 -fno-tree-vectorize $(SOURCES) -o $@

build/sanitized: $(SOURCES) $(HEADERS) Makefile | build
	$(CC) $(STRICT) $(SAN) $(SOURCES) -o $@

replay: | build
	sha256sum -c SHA256SUMS
	$(PYTHON) -I -B -W error generate.py --output build/replay
	$(PYTHON) -I -B -W error drift.py --output build/replay
	diff -r data build/replay

python:
	$(PYTHON) -I -B verify.py
	$(PYTHON) -I -O -B verify.py
	$(PYTHON) -I -B -W error verify.py

native: build/verifier
	./build/verifier

sanitize: build/sanitized
	ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1 ./build/sanitized

bench: build/verifier
	./build/verifier --bench

regen:
	$(PYTHON) -I -B -W error generate.py
	$(PYTHON) -I -B -W error drift.py
	sha256sum data/*.jsonl > SHA256SUMS

clean:
	$(RM) build/verifier build/sanitized build/replay/*.jsonl
	@if test -d build/replay; then rmdir build/replay; fi
	@if test -d build; then rmdir build; fi
