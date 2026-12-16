PYTHON ?= python3
RUN = $(PYTHON) -I -B -W error
STRICT = -std=c11 -Wall -Wextra -Werror -Wpedantic
FAST = $(STRICT) -O3 -fno-tree-vectorize
SAN = $(STRICT) -O1 -g -fsanitize=address,undefined -fno-sanitize-recover=all \
      -fno-omit-frame-pointer -no-pie
SOURCES = native/main.c native/kernels.c
HEADERS = native/api.h native/vector.h

export OMP_NUM_THREADS := 1
export ASAN_OPTIONS := detect_leaks=1:halt_on_error=1
export UBSAN_OPTIONS := halt_on_error=1

.PHONY: check python native sanitize bench regenerate clean
.NOTPARALLEL:

check: python native sanitize bench
	$(RM) build/verify build/sanitize build/table.bin

python:
	$(RUN) tests/regenerate.py

regenerate:
	$(RUN) tests/regenerate.py --write

build:
	mkdir -p $@

build/verify: $(SOURCES) $(HEADERS) Makefile | build
	$(CC) $(FAST) $(SOURCES) -o $@

build/sanitize: $(SOURCES) $(HEADERS) Makefile | build
	$(CC) $(SAN) $(SOURCES) -o $@

native: python build/verify
	$(RUN) tests/native.py build/verify "$(CC) $(FAST)"

sanitize: python build/sanitize
	$(RUN) tests/native.py build/sanitize "$(CC) $(SAN)"

bench: python build/verify
	build/verify build/table.bin --bench

clean:
	rm -rf build
