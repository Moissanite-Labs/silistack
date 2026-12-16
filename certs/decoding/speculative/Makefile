export CUDA_VISIBLE_DEVICES :=
export OMP_NUM_THREADS := 1
export WEIGHTS := 0
export LC_ALL := C
export ASAN_OPTIONS := halt_on_error=1:detect_leaks=1
export UBSAN_OPTIONS := halt_on_error=1
CC = gcc
PY = python3 -I -B
BASE = -std=c11 -Wall -Wextra -Werror
OPT = $(BASE) -O3
SAN = $(BASE) -O1 -fno-omit-frame-pointer -no-pie -fsanitize=address,undefined -fno-sanitize-recover=all
ENGINE = csrc/speculative_avx512.c csrc/tickets.c
HEADERS = csrc/speculative.h csrc/fixture.h csrc/tickets.h
DRIVER = $(ENGINE) csrc/test.c
.NOTPARALLEL:
.PHONY: all test bench mutate collect check replay clean

all: build/libspeculative.a build/native build/scalar build/sanitize

build:
	mkdir -p build

build/%.o: csrc/%.c $(HEADERS) | build
	$(CC) $(OPT) -c $< -o $@

build/libspeculative.a: build/speculative_avx512.o build/tickets.o
	ar rcs $@ $^

build/native: build/libspeculative.a csrc/test.c $(HEADERS)
	$(CC) $(OPT) csrc/test.c $< -o $@

build/scalar: $(DRIVER) $(HEADERS) | build
	$(CC) $(OPT) -DSC_FORCE_SCALAR $(DRIVER) -o $@

build/sanitize: $(DRIVER) $(HEADERS) | build
	$(CC) $(SAN) $(DRIVER) -o $@

build/bench: build/libspeculative.a csrc/bench.c $(HEADERS)
	$(CC) $(OPT) csrc/bench.c $< -o $@

bench: build/bench
	./build/bench

test: all
	$(PY) certify.py > build/certificate.json
	$(PY) certify.py --check build/certificate.json
	$(PY) tools/tests.py > build/tests.txt
	./build/native > build/native.txt
	./build/sanitize > build/sanitize.txt
	cmp build/native.txt build/sanitize.txt
	./build/scalar > build/scalar.txt
	cat build/tests.txt build/native.txt build/scalar.txt

mutate: | build
	$(PY) tools/paired.py > build/paired.json
	$(PY) tools/rational_mutations.py > build/rational.json
	$(PY) tools/vector_mutations.py > build/vector.json

collect: test mutate

check: test
	cmp results/certificate.json build/certificate.json
	sha256sum -c SHA256SUMS

replay:
	$(PY) tools/replay.py

clean:
	rm -rf build
