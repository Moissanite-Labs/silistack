export OMP_NUM_THREADS := 1
PYTHON ?= python3
STRICT := -std=c11 -Wall -Wextra -Werror -Wpedantic -fno-tree-vectorize
SANITIZE := -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer
SOURCES := native/engine.c native/kernels.h
BIN := .build/engine
SAN := .build/engine-sanitized

.PHONY: check python-check bench sanitize regenerate clean

check: python-check sanitize bench
	@echo "All checks passed (OMP_NUM_THREADS=$(OMP_NUM_THREADS))"

python-check:
	@set -eu; for flags in '-I -B' '-I -O -B' '-I -B -W error'; do \
		echo "$(PYTHON) $$flags"; \
		$(PYTHON) $$flags generate.py --check; \
		$(PYTHON) $$flags verify.py; \
		$(PYTHON) $$flags mutate.py; \
	done

regenerate:
	$(PYTHON) -I -B generate.py

$(BIN): $(SOURCES) Makefile
	mkdir -p .build
	$(CC) $(STRICT) -O3 native/engine.c -o $@

$(SAN): $(SOURCES) Makefile
	mkdir -p .build
	$(CC) $(STRICT) -O1 -g $(SANITIZE) -fno-pie -no-pie native/engine.c -o $@

sanitize: $(SAN)
	ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1 $(SAN)

bench: $(BIN)
	$(BIN) --bench

clean:
	rm -f $(BIN) $(SAN)
	@if [ -d .build ]; then rmdir .build; fi
