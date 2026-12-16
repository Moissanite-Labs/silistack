.NOTPARALLEL:
.DELETE_ON_ERROR:
export OMP_NUM_THREADS := 1
export WEIGHTS := 0
PYTHON ?= python3
STRICT := -std=c11 -O3 -Wall -Wextra -Werror
SAN := -g -fno-omit-frame-pointer -fsanitize=address,undefined -fno-sanitize-recover=all
SOURCES := csrc/main.c csrc/merge.c
PROGRAMS := $(sort $(wildcard src/*.py tests/*.py))

.PHONY: all check test r4 native sanitize bench regenerate manifest integrity clean
all: build/verify

build:
	mkdir -p build

build/verify: $(SOURCES) csrc/merge.h Makefile | build
	$(CC) $(CPPFLAGS) $(CFLAGS) $(STRICT) $(SOURCES) $(LDFLAGS) -o $@

build/sanitize: $(SOURCES) csrc/merge.h Makefile | build
	$(CC) $(CPPFLAGS) $(CFLAGS) $(STRICT) $(SAN) $(SOURCES) $(LDFLAGS) -o $@

test: build/verify
	$(PYTHON) -I -B src/certify.py
	$(PYTHON) -I -B -m unittest discover -s tests
	$(PYTHON) -I -B tests/mutations.py
	$(PYTHON) -I -B tests/corrupt.py
	$(PYTHON) -I -B tests/native.py

native: build/verify
	$(PYTHON) -I -B tests/native.py

sanitize: build/sanitize
	ASAN_OPTIONS=halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1 \
	  $(PYTHON) -I -B -W error tests/native.py --binary build/sanitize
	build/sanitize --bench

bench: build/verify
	build/verify --bench

r4: build/verify
	@set -eu; for f in $(PROGRAMS); do \
	  echo "Checking $$f"; \
	  $(PYTHON) -I -B "$$f" > build/plain.out; \
	  $(PYTHON) -I -O -B "$$f" > build/optimized.out; \
	  $(PYTHON) -I -B -W error "$$f" > build/strict.out; \
	  cmp build/plain.out build/optimized.out; \
	  cmp build/plain.out build/strict.out; \
	  if [ "$$f" = src/obstructions.py ]; then \
	    cmp data/obstructions.json build/plain.out; \
	  else cat build/plain.out; fi; \
	done
	@set -eu; for opts in '-I -B' '-I -O -B' '-I -B -W error'; do \
	  $(PYTHON) $$opts src/certify.py --generate > build/rows.jsonl; \
	  cmp data/certificates.jsonl build/rows.jsonl; \
	done

regenerate: | build
	$(PYTHON) -I -B src/certify.py --generate > build/rows.jsonl
	$(PYTHON) -I -B src/obstructions.py > build/obstructions.json
	mv build/rows.jsonl data/certificates.jsonl
	mv build/obstructions.json data/obstructions.json

manifest: | build
	git ls-files -z -- . ':!SHA256SUMS' > build/tracked
	xargs -0 sha256sum < build/tracked > build/sums
	mv build/sums SHA256SUMS

integrity: | build
	sha256sum --strict -c SHA256SUMS
	@if test -e .git; then \
	  git ls-files -- . ':!SHA256SUMS' > build/files && \
	  cut -c67- SHA256SUMS > build/covered && cmp build/files build/covered; \
	fi

check: integrity r4 sanitize

clean:
	rm -rf build
