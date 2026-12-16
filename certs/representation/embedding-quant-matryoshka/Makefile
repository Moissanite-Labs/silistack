export OMP_NUM_THREADS := 1
export LC_ALL := C
PYTHON ?= python3
STRICT := -std=c11 -O3 -Wall -Wextra -Werror
SAN := -g -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer -no-pie
KERNEL := csrc/kernels.c csrc/kernels.h
DATA := data/certificates.txt
DRIFT := data/drift.jsonl
.NOTPARALLEL:

.PHONY: all check test r4 native sanitize bench manifest integrity clean
all: build/libeq.so build/verify build/check_drift build/test_kernels build/bench

build:
	mkdir -p $@

build/libeq.so: $(KERNEL) | build
	$(CC) $(CPPFLAGS) $(CFLAGS) $(STRICT) -fPIC -shared $< -o $@

build/verify build/check_drift: build/%: csrc/%.c | build
	$(CC) $(CPPFLAGS) $(CFLAGS) $(STRICT) $< -o $@

build/bench build/test_kernels: build/%: csrc/%.c $(KERNEL) | build
	$(CC) $(CPPFLAGS) $(CFLAGS) $(STRICT) $< csrc/kernels.c -o $@

build/portable: csrc/test_kernels.c $(KERNEL) | build
	$(CC) $(CPPFLAGS) $(CFLAGS) $(STRICT) -DEQ_PORTABLE $< csrc/kernels.c -o $@

build/verify-san build/check_drift-san: build/%-san: csrc/%.c | build
	$(CC) $(CPPFLAGS) $(CFLAGS) $(STRICT) $(SAN) $< -o $@

build/test_kernels-san: csrc/test_kernels.c $(KERNEL) | build
	$(CC) $(CPPFLAGS) $(CFLAGS) $(STRICT) $(SAN) $< csrc/kernels.c -o $@

native: all build/portable
	build/verify $(DATA)
	build/check_drift > build/native.jsonl
	cmp $(DRIFT) build/native.jsonl
	build/test_kernels
	build/portable

r4: build/libeq.so build/verify
	@set -eu; for flags in '-I -B' '-I -O -B' '-I -B -W error'; do \
		echo "$(PYTHON) $$flags"; \
		$(PYTHON) $$flags src/certificates.py; \
		$(PYTHON) $$flags src/corpus.py > build/regenerated.txt; \
		cmp $(DATA) build/regenerated.txt; \
		$(PYTHON) $$flags src/drift.py > build/regenerated.jsonl; \
		cmp $(DRIFT) build/regenerated.jsonl; \
		$(PYTHON) $$flags src/records.py $(DATA); \
		for test in tests/test_*.py tests/mutations.py tests/corrupt.py; do \
			$(PYTHON) $$flags "$$test"; \
		done; \
	done

sanitize: build/test_kernels-san build/verify-san build/check_drift-san
	build/test_kernels-san
	build/check_drift-san > build/sanitized.jsonl
	cmp $(DRIFT) build/sanitized.jsonl
	$(PYTHON) -I -B -W error tests/corrupt.py build/verify-san

test: native r4
check: integrity test sanitize

bench: build/bench
	build/bench

# The checksum file cannot include its own digest.
manifest: | build
	git ls-files -z -- ':!SHA256SUMS' > build/tracked
	xargs -0 sha256sum < build/tracked > build/manifest
	mv build/manifest SHA256SUMS

integrity: | build
	sha256sum -c SHA256SUMS
	@if test -e .git; then \
		git ls-files -- ':!SHA256SUMS' > build/tracked-names && \
		cut -c67- SHA256SUMS | cmp build/tracked-names -; \
	fi

clean:
	rm -rf build
