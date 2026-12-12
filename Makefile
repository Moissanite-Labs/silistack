CC ?= cc
PYTHON ?= python3
export OMP_NUM_THREADS := 1
STRICT := -std=c11 -Wall -Wextra -Werror -Wpedantic
SAN := -O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all -no-pie
SOURCES := $(wildcard native/*.c)
HEADERS := $(wildcard native/*.h)

.PHONY: check python native sanitize bench data clean
.NOTPARALLEL:

check: python native sanitize

python:
	sha256sum -c SHA256SUMS
	$(PYTHON) -I -B verify.py
	$(PYTHON) -I -O -B verify.py
	$(PYTHON) -I -B -W error verify.py

native: build/verify
	./build/verify

sanitize: build/sanitize
	ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1 ./build/sanitize

bench: build/verify
	./build/verify --bench

data:
	$(PYTHON) -I -B -W error verify.py --generate

build/verify: $(SOURCES) $(HEADERS) Makefile
	mkdir -p build
	$(CC) $(STRICT) -O3 -fno-tree-vectorize $(SOURCES) -o $@

build/sanitize: $(SOURCES) $(HEADERS) Makefile
	mkdir -p build
	$(CC) $(STRICT) $(SAN) $(SOURCES) -o $@

clean:
	rm -rf build
