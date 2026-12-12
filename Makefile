CC ?= cc
PYTHON ?= python3
export OMP_NUM_THREADS := 1
STRICT := -std=c11 -Wall -Wextra -Werror -Wpedantic -fno-tree-vectorize
SAN := -O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all -no-pie
SOURCES := native/dense.c native/kernels.c native/tiled.c native/main.c
DEPS := $(SOURCES) native/attention.h Makefile

.PHONY: check native sanitize python bench generate clean
.NOTPARALLEL:
check: native sanitize python bench

build/attention: $(DEPS)
	mkdir -p build
	$(CC) $(STRICT) -O3 $(SOURCES) -o $@

build/sanitized: $(DEPS)
	mkdir -p build
	$(CC) $(STRICT) $(SAN) $(SOURCES) -o $@

native: build/attention
	./build/attention --check

sanitize: build/sanitized
	./build/sanitized --check
	$(PYTHON) -I -B -W error verify.py --native-only ./build/sanitized

python: build/attention
	$(PYTHON) -I -B verify.py --native ./build/attention
	$(PYTHON) -I -O -B verify.py --native ./build/attention
	$(PYTHON) -I -B -W error verify.py --native ./build/attention

bench: build/attention
	./build/attention --bench

generate:
	$(PYTHON) -I -B -W error verify.py --generate

clean:
	rm -f build/attention build/sanitized
