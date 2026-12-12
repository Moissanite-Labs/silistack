.DEFAULT_GOAL := verify
.NOTPARALLEL:

export OMP_NUM_THREADS := 1
export WEIGHTS := 0
PYTHON ?= python3
PY := $(PYTHON) -I -B
STRICT := -std=c11 -O3 -Wall -Wextra -Werror -Wpedantic
SAN := -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer -no-pie
KERNEL := csrc/kernel.c csrc/kernel.h
SCRIPTS := $(sort $(wildcard src/*.py tests/*.py))

.PHONY: verify test r4 sanitize replay bench clean checksums manifest

verify: checksums sanitize r4

build:
	mkdir -p $@

build/libspec.so: $(KERNEL) Makefile | build
	$(CC) $(CPPFLAGS) $(CFLAGS) $(STRICT) -fPIC -shared csrc/kernel.c $(LDFLAGS) -o $@

build/selftest: $(KERNEL) csrc/selftest.c Makefile | build
	$(CC) $(CPPFLAGS) $(CFLAGS) $(STRICT) $(SAN) csrc/kernel.c csrc/selftest.c $(LDFLAGS) -o $@

sanitize: build/selftest
	ASAN_OPTIONS=detect_leaks=1 UBSAN_OPTIONS=halt_on_error=1 ./build/selftest

replay:
	$(PY) src/records.py
	$(PY) tests/corpus.py

test: build/libspec.so
	@set -eu; for script in $(SCRIPTS); do $(PY) "$$script"; done

r4: build/libspec.so
	@set -eu; for script in $(SCRIPTS); do \
		echo "Checking $$script"; \
		$(PYTHON) -I -B "$$script" >build/default.out; \
		$(PYTHON) -I -O -B "$$script" >build/optimized.out; \
		$(PYTHON) -I -B -W error "$$script" >build/warnings.out; \
		cmp build/default.out build/optimized.out; \
		cmp build/default.out build/warnings.out; \
		cat build/default.out; \
	done
	@echo "Identical stdout across three modes for $(words $(SCRIPTS)) files"

bench: build/libspec.so
	$(PY) tests/native.py --bench

# Stage new files first. The manifest excludes itself.
manifest: | build
	git ls-files -z -- . ':!SHA256SUMS' | LC_ALL=C sort -z | xargs -0 sha256sum >build/manifest
	mv build/manifest SHA256SUMS

checksums: | build
	sha256sum --check --strict SHA256SUMS
	@if test -e .git; then \
		git ls-files -z -- . ':!SHA256SUMS' | LC_ALL=C sort -z | xargs -0 sha256sum >build/manifest; \
		cmp SHA256SUMS build/manifest; \
	fi

clean:
	rm -rf build
