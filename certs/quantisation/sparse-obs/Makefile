CC = gcc
PYTHON = python3
export OMP_NUM_THREADS = 1
export CUDA_VISIBLE_DEVICES =
export TMPDIR := $(CURDIR)/build/tmp
export ASAN_OPTIONS = halt_on_error=1:detect_leaks=1
export UBSAN_OPTIONS = halt_on_error=1:print_stacktrace=1
export CC
COMMON := -std=c11 -Wall -Wextra -Werror
SAN := -O1 -g -fno-omit-frame-pointer -fsanitize=address,undefined -fno-sanitize-recover=all -no-pie
RUN := $(PYTHON) -I -B -W error
BINS := build/verify build/verify-san build/bench build/bench-san

.PHONY: all test verify audit bench demo manifest clean
all: $(BINS)

build/tmp:
	mkdir -p $@

build/%.o: c/%.c c/spmv.h Makefile | build/tmp
	$(CC) $(COMMON) -O3 -c $< -o $@

build/%-san.o: c/%.c c/spmv.h Makefile | build/tmp
	$(CC) $(COMMON) $(SAN) -c $< -o $@

build/verify.o build/verify-san.o: c/exact.h c/sha256.h

build/verify build/bench: build/%: build/%.o build/spmv.o
	$(CC) $(COMMON) -O3 $^ -o $@

build/verify-san build/bench-san: build/%-san: build/%-san.o build/spmv-san.o
	$(CC) $(COMMON) $(SAN) $^ -o $@

test: verify audit

verify: all
	$(RUN) tests/parity.py

audit: all
	$(RUN) tests/mutations.py

bench: build/bench
	./build/bench

demo:
	$(RUN) python/binary64_demo.py

manifest:
	sha256sum -c SHA256SUMS

clean:
	rm -rf build
