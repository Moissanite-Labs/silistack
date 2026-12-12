export OMP_NUM_THREADS := 1
PYTHON ?= python3
PY := $(PYTHON) -I -B
CFLAGS := -O3 -std=c11 -Wall -Wextra -Werror
DEPS := $(wildcard csrc/*.c) $(wildcard csrc/*.h)
LIB := build/libternary.so
FALLBACK := build/scalar.so
SAN := -O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all

.PHONY: all check test parity bench corpus verify clean hashes native-test sanitize
all: $(LIB)

build:
	mkdir -p $@

$(LIB): $(DEPS) | build
	$(CC) $(CFLAGS) -fPIC -shared $(filter %.c,$^) -o $@

$(FALLBACK): $(DEPS) | build
	$(CC) $(CFLAGS) -DTERNARY_SCALAR_ONLY -fPIC -shared $(filter %.c,$^) -o $@

build/native_check: tests/native_check.c $(DEPS) | build
	$(CC) $(CFLAGS) -Icsrc $(filter %.c,$^) -o $@

native-test: build/native_check
	./build/native_check

sanitize: tests/native_check.c $(DEPS) | build
	$(CC) $(CFLAGS) $(SAN) -Icsrc $(filter %.c,$^) -o build/sanitize
	./build/sanitize
	$(CC) $(CFLAGS) $(SAN) -DTERNARY_SCALAR_ONLY -Icsrc $(filter %.c,$^) -o build/sanitize_scalar
	./build/sanitize_scalar

test: native-test $(LIB) $(FALLBACK)
	$(PY) -m unittest discover -s tests
	$(PY) tests/adversarial.py

parity: $(LIB) $(FALLBACK)
	@set -eu; for flags in '-I -B' '-I -O -B' '-I -B -W error'; do \
		echo "$(PYTHON) $$flags"; \
		for script in src/*.py tests/*.py; do \
			$(PYTHON) $$flags "$$script"; \
		done; \
	done

check: hashes native-test parity

verify: $(LIB)
	$(PY) src/corpus.py

corpus:
	$(PY) src/corpus.py --write

bench: $(LIB)
	$(PY) src/benchmark.py --time

hashes:
	sha256sum -c SHA256SUMS

clean:
	rm -rf build
