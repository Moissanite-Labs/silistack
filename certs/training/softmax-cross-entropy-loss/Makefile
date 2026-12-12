export OMP_NUM_THREADS := 1
PYTHON ?= python3
STRICT := -std=c11 -Wall -Wextra -Werror -Wpedantic
OPT := -O3 -fno-tree-vectorize
SAN := -O1 -g -fno-omit-frame-pointer -fsanitize=address,undefined -fno-sanitize-recover=all
SOURCES := $(wildcard native/*.c)
HEADERS := $(wildcard native/*.h)

.PHONY: check python native sanitize bench regenerate clean
.NOTPARALLEL:
.INTERMEDIATE: .build/verify .build/sanitize

check: python native sanitize bench

python:
	@set -eu; for flags in '-I -B' '-I -O -B' '-I -B -W error'; do \
		echo "$(PYTHON) $$flags"; \
		$(PYTHON) $$flags generate.py --check; \
		$(PYTHON) $$flags verify.py; \
		$(PYTHON) $$flags formats.py; \
	done

regenerate:
	$(PYTHON) -I -B generate.py

native: .build/verify
	$<

sanitize: .build/sanitize
	ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1 $<

bench: .build/verify
	$< --bench

.build/verify: $(SOURCES) $(HEADERS) Makefile | .build
	$(CC) $(STRICT) $(OPT) $(SOURCES) -o $@

.build/sanitize: $(SOURCES) $(HEADERS) Makefile | .build
	$(CC) $(STRICT) $(SAN) $(SOURCES) -o $@

.build:
	mkdir -p $@

clean:
	$(RM) .build/verify .build/sanitize
	@if test -d .build; then rmdir .build; fi
