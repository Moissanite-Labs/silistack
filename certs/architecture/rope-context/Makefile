export OMP_NUM_THREADS := 1
export PYTHONDONTWRITEBYTECODE := 1
PYTHON ?= python3
CFLAGS := -O3 -std=c11 -Wall -Wextra -Werror
CFILES := csrc/rope.c csrc/rope.h

.PHONY: all check test native clean bench verify drift adversarial checksums manifest sanitize

all: build/librope.so build/test build/test_scalar

build:
	mkdir -p build

build/librope.so: $(CFILES) | build
	$(CC) $(CFLAGS) -fPIC -shared csrc/rope.c -o $@

build/test: csrc/test.c $(CFILES) | build
	$(CC) $(CFLAGS) csrc/rope.c csrc/test.c -o $@

build/test_scalar: csrc/test.c $(CFILES) | build
	$(CC) $(CFLAGS) -DROPE_SCALAR_ONLY csrc/rope.c csrc/test.c -o $@

native: all
	./build/test
	./build/test_scalar
	$(PYTHON) -I -B src/native.py

sanitize: | build
	$(CC) $(CFLAGS) -g -fsanitize=address,undefined -fno-sanitize-recover=all \
		-fno-omit-frame-pointer csrc/rope.c csrc/test.c -o build/test_sanitize
	./build/test_sanitize

bench: build/librope.so
	$(PYTHON) -I -B src/native.py --bench

drift:
	$(PYTHON) -I -B src/drift.py

verify: | build
	$(PYTHON) -I -B src/verify.py
	$(PYTHON) -I -B src/generate.py > build/records.jsonl
	cmp data/records.jsonl build/records.jsonl

test: all
	$(PYTHON) -I -B -m unittest discover -s tests

adversarial:
	$(PYTHON) -I -B tests/test_mutations.py
	$(PYTHON) -I -B tests/test_records.py

check: checksums native
	@set -eu; for mode in "-I -B" "-I -O -B" "-I -B -W error"; do \
		echo "$(PYTHON) $$mode"; \
		$(PYTHON) $$mode src/generate.py > build/records.jsonl; \
		cmp data/records.jsonl build/records.jsonl; \
		$(PYTHON) $$mode src/verify.py; \
		$(PYTHON) $$mode src/native.py; \
		$(PYTHON) $$mode src/drift.py > build/drift-current.json; \
		if test "$$mode" = "-I -B"; then cp build/drift-current.json build/drift.json; fi; \
		cmp build/drift-current.json build/drift.json; \
		$(PYTHON) $$mode -m unittest discover -s tests; \
	done

checksums:
	sha256sum -c SHA256SUMS

manifest:
	git ls-files -z -- . ':!SHA256SUMS' | LC_ALL=C sort -z | xargs -0 sha256sum > SHA256SUMS

clean:
	@for file in build/librope.so build/test build/test_scalar build/test_sanitize \
		build/records.jsonl build/drift-current.json build/drift.json; do \
		if test -f "$$file"; then rm "$$file"; fi; \
	done
	@if test -d build; then rmdir build; fi
