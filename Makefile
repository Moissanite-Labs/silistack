export CUDA_VISIBLE_DEVICES :=
export OMP_NUM_THREADS := 1
export WEIGHTS := 0
CC = gcc
BASE = -std=c11 -Wall -Wextra -Werror -ffp-contract=off -fno-tree-vectorize
OPT = $(BASE) -O3
SAN = $(BASE) -O1 -g -fno-omit-frame-pointer -no-pie -fsanitize=address,undefined -fno-sanitize-recover=all
KERNEL = csrc/flash_kv_avx512.c
HEAD = csrc/flash_kv.h
DRIVER = $(KERNEL) csrc/driver.c
PY = python3 -I -B

.PHONY: all check bench mutate clean
all: build/native build/sanitize build/scalar

build:
	mkdir -p $@

build/native: $(DRIVER) $(HEAD) | build
	$(CC) $(OPT) $(DRIVER) -o $@ -lm

build/scalar: $(DRIVER) $(HEAD) | build
	$(CC) $(OPT) -DKV_SCALAR_ONLY $(DRIVER) -o $@ -lm

build/sanitize: $(DRIVER) $(HEAD) | build
	$(CC) $(SAN) $(DRIVER) -o $@ -lm

build/bench: csrc/bench.c $(KERNEL) $(HEAD) | build
	$(CC) $(OPT) csrc/bench.c $(KERNEL) -o $@ -lm

bench: build/bench
	./build/bench

check:
	$(PY) scripts/verify.py

mutate:
	$(PY) scripts/mutate.py
	$(PY) scripts/exact_mutations.py
	$(PY) scripts/vector_mutations.py

clean:
	rm -rf build
