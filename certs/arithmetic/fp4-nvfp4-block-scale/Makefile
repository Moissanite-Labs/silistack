export OMP_NUM_THREADS := 1

STRICT := -std=c11 -Wall -Wextra -Werror -Wpedantic
SAN := -O1 -g -fno-omit-frame-pointer -fno-pie -no-pie -fsanitize=address,undefined -fno-sanitize-recover=all
SOURCES := native/engine.c native/check.c native/bench.c
NATIVE := $(SOURCES) native/engine.h
PYTHON := python3

.PHONY: check python native sanitize bench mutate regenerate clean
.NOTPARALLEL:

check: python native sanitize mutate

build:
	mkdir -p build

build/verifier: $(NATIVE) | build
	$(CC) $(STRICT) -O3 $(SOURCES) -o $@

build/sanitized: $(NATIVE) | build
	$(CC) $(STRICT) $(SAN) $(SOURCES) -o $@

python: | build
	sha256sum -c data/SHA256SUMS
	$(PYTHON) -I -B generate.py --check
	$(PYTHON) -I -B verify.py --export build/vectors.txt
	$(PYTHON) -I -O -B generate.py --check
	$(PYTHON) -I -O -B verify.py --export build/optimized.txt
	$(PYTHON) -I -B -W error generate.py --check
	$(PYTHON) -I -B -W error verify.py --export build/warnings.txt
	cmp build/vectors.txt build/optimized.txt
	cmp build/vectors.txt build/warnings.txt

native: python build/verifier
	build/verifier --vectors build/vectors.txt --bench

sanitize: python build/sanitized
	ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1 build/sanitized --vectors build/vectors.txt

mutate: native
	$(PYTHON) -I -B -W error mutate.py --compiler "$(CC)" --flags "$(STRICT)"

bench: native

regenerate:
	$(PYTHON) -I -B -W error generate.py

clean:
	rm -rf build
