CC ?= cc
PYTHON ?= python3
export CUDA_VISIBLE_DEVICES :=
export OMP_NUM_THREADS := 1
export WEIGHTS := 0
export ASAN_OPTIONS := halt_on_error=1:detect_leaks=1:quarantine_size_mb=8
export UBSAN_OPTIONS := halt_on_error=1
BASE = -std=c11 -Wall -Wextra -Werror -Icsrc
FAST = $(BASE) -O3
SAN = $(BASE) -O1 -g1 -fno-omit-frame-pointer -fsanitize=address,undefined -fno-sanitize-recover=all -no-pie
SRC = csrc/moe_routing_avx512.c
INC = csrc/moe_routing.h csrc/certificates.inc
.NOTPARALLEL:
.PHONY: all check replay bench clean native-tests

all: build/libmoe_routing.a build/bench

build:
	mkdir -p $@

build/router.o: $(SRC) $(INC) | build
	$(CC) $(FAST) -c $< -o $@

build/libmoe_routing.a: build/router.o
	$(AR) rcs $@ $<

build/bench: csrc/bench.c build/router.o
	$(CC) $(FAST) $^ -o $@

build/san.o: $(SRC) $(INC) | build
	$(CC) $(SAN) -c $< -o $@

build/bench-san: csrc/bench.c build/san.o
	$(CC) $(SAN) $^ -o $@

build/bench-scalar: csrc/bench.c $(SRC) $(INC) | build
	$(CC) $(FAST) -DMOE_DISABLE_AVX512 csrc/bench.c $(SRC) -o $@

# tests/probe.py creates a private copy of each mutated checker in build/.
native-tests: all build/bench-san build/bench-scalar
	$(CC) $(FAST) tests/native.c build/router.o -o build/control
	$(CC) $(SAN) tests/native.c build/san.o -o build/control-san
	$(CC) $(FAST) -Ibuild -DTEST_VARIANTS tests/native.c build/group*.c build/router.o -o build/variants
	$(CC) $(SAN) -Ibuild -DTEST_VARIANTS tests/native.c build/group*.c build/san.o -o build/variants-san

bench: build/bench
	@build/bench --bench

check:
	$(PYTHON) -I -B verify.py

replay:
	$(PYTHON) -I -B verify.py --replay
	sha256sum -c SHA256SUMS

clean:
	rm -rf build
