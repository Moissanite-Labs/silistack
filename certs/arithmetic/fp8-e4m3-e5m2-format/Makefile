export OMP_NUM_THREADS := 1
PYTHON ?= python3
STRICT := -std=c11 -Wall -Wextra -Werror -Wpedantic
SAN := -O1 -g -fno-omit-frame-pointer -fsanitize=address,undefined -fno-sanitize-recover=all -no-pie
SOURCES := native/engine.c native/check.c
DEPS := $(SOURCES) native/engine.h Makefile
VERIFY := generate.py verify_tables.py verify_algebra.py verify_witnesses.py tests/api.py tests/cross.py tests/mutations.py

.PHONY: check native sanitize python bench regen clean

check: native sanitize python
	@echo 'PASS make check'

build:
	mkdir -p $@

build/check: $(DEPS) | build
	$(CC) $(STRICT) -O3 $(SOURCES) -o $@

build/check.o: native/check.c native/engine.h Makefile | build
	$(CC) $(STRICT) -O1 -c $< -o $@

build/scalar: $(DEPS) | build
	$(CC) $(STRICT) -O3 -DFP8_SCALAR_ONLY $(SOURCES) -o $@

build/sanitize: $(DEPS) | build
	$(CC) $(STRICT) $(SAN) $(SOURCES) -o $@

native: build/check build/scalar
	./build/check
	./build/scalar

sanitize: build/sanitize
	ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1 ./build/sanitize

python: build/check build/scalar build/check.o
	sha256sum -c SHA256SUMS
	@set -eu; for flags in '-I -B' '-I -O -B' '-I -B -W error'; do \
		echo "$(PYTHON) $$flags"; \
		for script in $(VERIFY); do $(PYTHON) $$flags "$$script"; done; \
		$(PYTHON) $$flags tests/native_mutations.py $(CC) $(STRICT) -O1; \
	done

bench: build/check
	./build/check --bench

regen:
	$(PYTHON) -I -B -W error generate.py --write

clean:
	rm -rf build
