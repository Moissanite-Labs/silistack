export OMP_NUM_THREADS := 1
PYTHON ?= python3
MODES := '-I -B' '-I -O -B' '-I -B -W error'
STRICT := -std=c11 -Wall -Wextra -Wpedantic -Werror -fno-tree-vectorize
SAN := -O1 -g -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer -no-pie
SOURCES := native/kernels.c native/verify.c
DEPS := $(SOURCES) native/kernels.h Makefile
TABLES := data/geometry.json data/bounds.json

.NOTPARALLEL:
.PHONY: check proofs regenerate mutations native-check native-mutations sanitize bench clean
check: proofs mutations native-check native-mutations sanitize bench

proofs:
	@set -e; for flags in $(MODES); do \
	    echo "$(PYTHON) $$flags"; \
	    for domain in geometry bounds; do \
	        $(PYTHON) $$flags generate_$$domain.py --check; \
	        $(PYTHON) $$flags verify_$$domain.py; \
	    done; \
	done
	sha256sum $(TABLES) | cmp - SHA256SUMS
	sha256sum -c --strict SHA256SUMS

regenerate:
	$(PYTHON) -I -B -W error generate_geometry.py --write
	$(PYTHON) -I -B -W error generate_bounds.py --write
	sha256sum $(TABLES) > SHA256SUMS

mutations:
	$(PYTHON) -I -B -W error tests/geometry_mutations.py
	$(PYTHON) -I -B -W error tests/bounds_mutations.py

build:
	mkdir -p $@

build/verify: $(DEPS) | build
	$(CC) $(CFLAGS) $(STRICT) -O3 $(SOURCES) -o $@

build/sanitized: $(DEPS) | build
	$(CC) $(CFLAGS) $(STRICT) $(SAN) $(SOURCES) -o $@

native-check: build/verify
	./build/verify
	@set -e; for flags in $(MODES); do \
	    echo "$(PYTHON) $$flags"; \
	    $(PYTHON) $$flags tests/crosscheck.py $<; \
	    $(PYTHON) $$flags tests/head.py $<; \
	done

native-mutations: build/verify
	$(PYTHON) -I -B -W error tests/native_mutations.py $(CC) $(CFLAGS) $(STRICT)

sanitize: build/sanitized
	ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1 ./build/sanitized

bench: build/verify
	./build/verify --bench

clean:
	$(RM) build/verify build/sanitized
