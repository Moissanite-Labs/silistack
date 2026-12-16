export OMP_NUM_THREADS := 1
PYTHON ?= python3
STRICT := -std=c11 -Wall -Wextra -Werror -Wpedantic
RELEASE := -O3 -fno-tree-vectorize
SAN := -O1 -g -fno-omit-frame-pointer -fno-pie -no-pie -fsanitize=address,undefined -fno-sanitize-recover=all
SCRIPTS := scripts/generate.py scripts/verify_attention.py scripts/verify_systems.py scripts/verify_drift.py
KERNELS := native/kernels.c native/kernels.h

.PHONY: check python native sanitize bench regenerate clean
.NOTPARALLEL: check
check: python native sanitize bench
	@echo "PASS make check"

python:
	sha256sum --check --strict SHA256SUMS
	@set -eu; for mode in '-I -B' '-I -O -B' '-I -B -W error'; do \
		echo "$(PYTHON) $$mode"; \
		for script in $(SCRIPTS); do $(PYTHON) $$mode "$$script"; done; \
	done

native: build/verify
	./build/verify

sanitize: build/verify-san build/bench-san
	ASAN_OPTIONS=detect_leaks=1 UBSAN_OPTIONS=halt_on_error=1 ./build/verify-san
	ASAN_OPTIONS=detect_leaks=1 UBSAN_OPTIONS=halt_on_error=1 ./build/bench-san >/dev/null

bench: build/bench
	./build/bench

build:
	mkdir -p $@

build/%-san: native/%.c $(KERNELS) Makefile | build
	$(CC) $(CPPFLAGS) $(CFLAGS) $(STRICT) $(SAN) $< native/kernels.c $(LDFLAGS) -o $@

build/%: native/%.c $(KERNELS) Makefile | build
	$(CC) $(CPPFLAGS) $(CFLAGS) $(STRICT) $(RELEASE) $< native/kernels.c $(LDFLAGS) -o $@

regenerate:
	$(PYTHON) -I -B -W error scripts/generate.py --write

clean:
	rm -rf build
