export OMP_NUM_THREADS := 1
export WEIGHTS := 0

PYTHON ?= python3
STRICT := -std=c11 -O3 -Wall -Wextra -Werror
SANITIZE := -g -fno-omit-frame-pointer -fsanitize=address,undefined -fno-sanitize-recover=all
KERNEL := csrc/replay.c csrc/replay.h csrc/lanes.inc
SOURCES := csrc/replay.c csrc/main.c
SCRIPTS := $(sort $(wildcard src/*.py tests/*.py) verify.py)

.NOTPARALLEL:
.PHONY: all test check parity verify data bench sanitize hashes manifest clean

all: build/replay build/libreplay.so

build:
	mkdir -p $@

build/libreplay.so: $(KERNEL) | build
	$(CC) $(CFLAGS) $(STRICT) -fPIC -shared csrc/replay.c -o $@

build/replay: $(KERNEL) csrc/main.c | build
	$(CC) $(CFLAGS) $(STRICT) $(SOURCES) -o $@

build/sanitize: $(KERNEL) csrc/main.c | build
	$(CC) $(CFLAGS) $(STRICT) $(SANITIZE) $(SOURCES) -o $@

verify:
	$(PYTHON) -I -B verify.py

data:
	$(PYTHON) -I -B verify.py --write

test: all verify
	./build/replay
	$(PYTHON) -I -B -m unittest discover -s tests

parity: all
	@set -eu; for script in $(SCRIPTS); do \
	  echo "Checking $$script"; \
	  $(PYTHON) -I -B "$$script" > build/plain; \
	  $(PYTHON) -I -O -B "$$script" > build/optimized; \
	  $(PYTHON) -I -B -W error "$$script" > build/strict; \
	  cmp build/plain build/optimized; cmp build/plain build/strict; \
	done

check: hashes test parity sanitize

sanitize: build/sanitize
	ASAN_OPTIONS=detect_leaks=1:quarantine_size_mb=16 ./build/sanitize

bench: build/replay
	./build/replay --bench

hashes:
	sha256sum --check --strict SHA256SUMS

manifest:
	git ls-files -z -- . ':!SHA256SUMS' | xargs -0 sha256sum > SHA256SUMS

clean:
	rm -rf build
