.DEFAULT_GOAL := check
.DELETE_ON_ERROR:
.NOTPARALLEL:

override export OMP_NUM_THREADS := 1
PYTHON ?= python3
CC ?= cc
STRICT := -std=c11 -Wall -Wextra -Werror -Wpedantic
SAN := -O1 -g -fno-omit-frame-pointer -fsanitize=address,undefined -fno-sanitize-recover=all -no-pie
SOURCES := $(wildcard native/*.c)
HEADERS := $(wildcard native/*.h)
SCRIPTS := python/generate.py python/check_ring.py python/check_systems.py python/check_binary32.py

.PHONY: check python-check native-check sanitize bench regenerate clean

check: python-check native-check sanitize
	@echo "check PASS OMP_NUM_THREADS=$(OMP_NUM_THREADS)"

python-check:
	sha256sum --strict --check SHA256SUMS
	@set -eu; for mode in '-I -B' '-I -O -B' '-I -B -W error'; do \
		echo "$(PYTHON) $$mode"; \
		for script in $(SCRIPTS); do $(PYTHON) $$mode "$$script"; done; \
	done

build:
	mkdir -p $@

build/verify: $(SOURCES) $(HEADERS) Makefile | build
	$(CC) $(CPPFLAGS) $(CFLAGS) $(STRICT) -O3 -fno-tree-vectorize $(SOURCES) $(LDFLAGS) -o $@

build/sanitize: $(SOURCES) $(HEADERS) Makefile | build
	$(CC) $(CPPFLAGS) $(CFLAGS) $(STRICT) $(SAN) $(SOURCES) $(LDFLAGS) -o $@

native-check: build/verify
	./build/verify

sanitize: build/sanitize
	ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1 ./build/sanitize

bench: build/verify
	./build/verify --bench

regenerate:
	$(PYTHON) -I -B -W error python/generate.py --write

clean:
	rm -f build/verify build/sanitize
