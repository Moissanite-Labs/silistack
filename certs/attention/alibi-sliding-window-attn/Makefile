export OMP_NUM_THREADS := 1
PYTHON ?= python3
STRICT := -std=c11 -Wall -Wextra -Werror -Wpedantic -fno-tree-vectorize
SAN := -O1 -g -fno-omit-frame-pointer -fsanitize=address,undefined -fno-sanitize-recover=all -no-pie
SOURCES := $(wildcard native/*.c)
HEADERS := $(wildcard native/*.h)

.NOTPARALLEL:
.PHONY: check python-check mutations native-check native-mutations sanitize bench regenerate clean
check: python-check mutations native-check native-mutations sanitize bench

python-check:
	$(PYTHON) -I -B -W error generate.py --check
	sha256sum -c SHA256SUMS
	@set -e; for flags in '-I -B' '-I -O -B' '-I -B -W error'; do \
	    echo "$(PYTHON) $$flags"; \
	    $(PYTHON) $$flags verify_bias.py; \
	    $(PYTHON) $$flags verify_window.py; \
	done

mutations:
	$(PYTHON) -I -B -W error tests/mutations.py

regenerate:
	$(PYTHON) -I -B -W error generate.py --write

build:
	mkdir -p $@

build/verify: $(SOURCES) $(HEADERS) Makefile | build
	$(CC) $(CFLAGS) $(STRICT) -O3 $(SOURCES) -o $@

build/sanitized: $(SOURCES) $(HEADERS) Makefile | build
	$(CC) $(CFLAGS) $(STRICT) $(SAN) $(SOURCES) -o $@

native-check: build/verify
	./build/verify

native-mutations: build/verify
	$(PYTHON) -I -B -W error tests/native_mutations.py $(CC) $(CFLAGS) $(STRICT)

sanitize: build/sanitized
	ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1 ./build/sanitized

bench: build/verify
	./build/verify --bench

clean:
	@for f in build/verify build/sanitized; do if test -f "$$f"; then unlink "$$f"; fi; done
