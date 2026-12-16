export OMP_NUM_THREADS := 1
PYTHON ?= python3
STRICT = -std=c11 -Wall -Wextra -Werror -Wpedantic
SOURCES = native/gates.c native/verify.c
SANITIZE = -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer

.PHONY: check test-python test-native sanitize bench regenerate clean
.NOTPARALLEL:
check: test-python test-native sanitize bench

build:
	mkdir -p $@

build/verifier: $(SOURCES) native/gates.h Makefile | build
	$(CC) $(CPPFLAGS) $(CFLAGS) $(STRICT) -O3 -fno-tree-vectorize $(SOURCES) $(LDFLAGS) -o $@

build/sanitized: $(SOURCES) native/gates.h Makefile | build
	$(CC) $(CPPFLAGS) $(CFLAGS) $(STRICT) -O1 -g -fno-pie -no-pie $(SANITIZE) $(SOURCES) $(LDFLAGS) -o $@

test-python: build/verifier
	$(PYTHON) -I -B -W error generate.py
	./build/verifier --fixture >build/fixtures.jsonl
	$(PYTHON) -I -B verify.py --native build/fixtures.jsonl >build/plain.txt
	$(PYTHON) -I -O -B verify.py --native build/fixtures.jsonl >build/optimized.txt
	$(PYTHON) -I -B -W error verify.py --native build/fixtures.jsonl >build/strict.txt
	cmp build/plain.txt build/optimized.txt
	cmp build/plain.txt build/strict.txt
	cat build/plain.txt

test-native: build/verifier
	./build/verifier

sanitize: build/sanitized
	ASAN_OPTIONS=halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1 ./build/sanitized

bench: build/verifier
	./build/verifier --bench

regenerate:
	$(PYTHON) -I -B -W error generate.py --write

clean:
	$(RM) build/verifier build/sanitized build/fixtures.jsonl build/plain.txt build/optimized.txt build/strict.txt
	@if test -d build; then rmdir build; fi
