export OMP_NUM_THREADS := 1
PYTHON ?= python3
STRICT := -std=c11 -Wall -Wextra -Werror -Wpedantic
OPT := -O3 -fno-tree-vectorize
SAN := -O1 -g -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer -no-pie
SOURCES := native/engine.c native/main.c native/reference.c
DEPS := $(SOURCES) native/engine.h native/kernel.inc Makefile
DATASETS := edges gradients norms

.PHONY: check integrity python mutants native bench sanitize regenerate clean
.NOTPARALLEL:
check: integrity python mutants sanitize bench

build:
	mkdir -p build

integrity: | build
	sha256sum data/*.jsonl > build/actual.sha256
	cmp SHA256SUMS build/actual.sha256
	sha256sum -c SHA256SUMS

python: | build
	@set -eu; for mode in '-I -B' '-I -O -B' '-I -B -W error'; do \
		echo "$(PYTHON) $$mode"; \
		for name in $(DATASETS); do \
			$(PYTHON) $$mode generate_$$name.py > build/$$name.jsonl; \
			cmp data/$$name.jsonl build/$$name.jsonl; \
			$(PYTHON) $$mode verify_$$name.py; \
		done; \
	done

mutants: | build
	@CC="$(CC)" STRICT="$(STRICT)" PYTHON="$(PYTHON)" sh tests/mutate.sh

build/verifier: $(DEPS) | build
	$(CC) $(STRICT) $(OPT) $(SOURCES) -o $@

build/sanitized: $(DEPS) | build
	$(CC) $(STRICT) $(SAN) $(SOURCES) -o $@

build/ieee: tests/ieee.c Makefile | build
	$(CC) $(STRICT) $(OPT) $< -lm -o $@

build/ieee-san: tests/ieee.c Makefile | build
	$(CC) $(STRICT) $(SAN) $< -lm -o $@

native: build/verifier build/ieee
	./build/ieee
	./build/verifier

bench: build/verifier build/ieee
	./build/ieee
	./build/verifier --bench

sanitize: build/sanitized build/ieee-san
	./build/ieee-san
	./build/sanitized

regenerate: | build
	@set -eu; for name in $(DATASETS); do \
		$(PYTHON) -I -B -W error generate_$$name.py > build/$$name.jsonl; \
		mv build/$$name.jsonl data/$$name.jsonl; \
	done
	sha256sum data/*.jsonl > SHA256SUMS

clean:
	rm -rf build
