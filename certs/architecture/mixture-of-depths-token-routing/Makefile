export OMP_NUM_THREADS := 1
PYTHON ?= python3
STRICT := -std=c11 -Wall -Wextra -Werror -Wpedantic
SAN := -O1 -g -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer -no-pie
SOURCES := native/engine.c native/verify.c
DEPS := $(SOURCES) native/engine.h native/kernel.inc Makefile

.PHONY: check python native sanitize bench regenerate clean
.NOTPARALLEL:
check: python sanitize bench

python:
	cd data && sha256sum -c SHA256SUMS
	@set -e; for flags in '-I -B' '-I -O -B' '-I -B -W error'; do \
		echo "$(PYTHON) $$flags"; \
		$(PYTHON) $$flags generate.py --check; \
		$(PYTHON) $$flags verify.py; \
		$(PYTHON) $$flags exhaustive.py; \
	done

regenerate:
	$(PYTHON) -I -B -W error generate.py

build:
	mkdir -p $@

build/verifier: $(DEPS) | build
	$(CC) $(STRICT) -O3 -fno-tree-vectorize $(SOURCES) -o $@

build/sanitized: $(DEPS) | build
	$(CC) $(STRICT) $(SAN) $(SOURCES) -o $@

native: build/verifier
	./build/verifier

bench: build/verifier
	./build/verifier --bench

sanitize: build/sanitized
	ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1 ./build/sanitized

clean:
	rm -f build/verifier build/sanitized
