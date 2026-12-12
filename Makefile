CC = gcc
PY = python3 -I -B -W error
BASE = -std=c11 -Wall -Wextra -Werror -Ic
OPT = $(BASE) -O3
SAN = $(BASE) -O1 -g -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer -no-pie
CS = $(wildcard c/*.c)
HS = $(wildcard c/*.h)
DATA = data/certificates.txt
export OMP_NUM_THREADS = 1
export CUDA_VISIBLE_DEVICES =
export TMPDIR := $(CURDIR)/build/tmp
export ASAN_OPTIONS = detect_leaks=1:halt_on_error=1
export UBSAN_OPTIONS = halt_on_error=1

.PHONY: all check audit bench demo regenerate clean manifest
all: build/verify build/verify-san
build/tmp:
	mkdir -p $@
build/verify: $(CS) $(HS) Makefile | build/tmp
	$(CC) $(OPT) $(CS) -o $@
build/verify-san: $(CS) $(HS) Makefile | build/tmp
	$(CC) $(SAN) $(CS) -o $@
build/benchmark: c/kernel.c c/kernel.h bench/benchmark.c Makefile | build/tmp
	$(CC) $(OPT) c/kernel.c bench/benchmark.c -o $@
build/kernel-test: tests/kernel.c c/kernel.c c/kernel.h Makefile | build/tmp
	$(CC) $(OPT) tests/kernel.c c/kernel.c -o $@
build/kernel-test-san: tests/kernel.c c/kernel.c c/kernel.h Makefile | build/tmp
	$(CC) $(SAN) tests/kernel.c c/kernel.c -o $@
build/unit-san: tests/unit.c c/rat.c c/rat.h c/sha256.h c/sha256.c Makefile | build/tmp
	$(CC) $(SAN) tests/unit.c c/rat.c c/sha256.c -o $@
check: all build/kernel-test build/kernel-test-san build/unit-san
	$(PY) tests/check.py
audit: check
	$(PY) tests/mutate.py
demo:
	$(PY) demo/drift.py
bench: build/benchmark
	$(PY) bench/run.py build/benchmark $(DATA)
regenerate: | build/tmp
	$(PY) python/generate.py > build/certificates.txt
	mv build/certificates.txt $(DATA)
manifest:
	sha256sum -c SHA256SUMS
clean:
	rm -rf build
