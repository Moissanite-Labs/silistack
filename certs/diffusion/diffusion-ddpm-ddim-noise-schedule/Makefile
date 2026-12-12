.PHONY: check python-check native-check sanitize bench clean
.NOTPARALLEL:
override export OMP_NUM_THREADS := 1
PYTHON ?= python3
STRICT := -std=c11 -Wall -Wextra -Werror -Wpedantic
SOURCES := native/main.c native/engine.c
SANITIZERS := -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer

check: python-check native-check sanitize

python-check:
	@set -eu; tmp=$$(mktemp -d); trap 'rm -rf -- "$${tmp:?}"' EXIT; \
	for mode in '-I -B' '-I -O -B' '-I -B -W error'; do \
		echo "$(PYTHON) $$mode"; \
		out=$$(mktemp -d "$$tmp/run.XXXXXX"); \
		$(PYTHON) $$mode generate.py "$$out"; \
		diff -r data "$$out"; \
		$(PYTHON) $$mode identities.py; \
		$(PYTHON) $$mode verify.py; \
		$(PYTHON) $$mode vlb.py; \
		$(PYTHON) $$mode obstructions.py; \
		$(PYTHON) $$mode tests/mutate.py; \
	done
	cd data && sha256sum -c SHA256SUMS

build:
	mkdir -p $@

build/verifier: $(SOURCES) native/engine.h Makefile | build
	$(CC) $(STRICT) -O3 -fno-tree-vectorize $(SOURCES) -o $@

build/sanitized: $(SOURCES) native/engine.h Makefile | build
	$(CC) $(STRICT) -O1 -g $(SANITIZERS) -no-pie $(SOURCES) -o $@

bench native-check: build/verifier
	./build/verifier --bench

sanitize: build/sanitized
	ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1 ./build/sanitized

clean:
	rm -f build/verifier build/sanitized
