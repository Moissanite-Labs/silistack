CC = gcc
WARN = -std=c11 -Wall -Wextra -Werror -Ic
OPT = $(WARN) -O3
SAN = $(WARN) -O1 -g -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer -no-pie
PY = python3 -I -B
export TMPDIR := $(CURDIR)/build
export OMP_NUM_THREADS := 1
export CUDA_VISIBLE_DEVICES :=
export ASAN_OPTIONS := halt_on_error=1:detect_leaks=1
export UBSAN_OPTIONS := halt_on_error=1
export CC

UNITS = main algebra moments quant arith fwht sha256
HEADERS = c/cert.h c/fwht.h c/sha256.h
BIN = verify kernel_test limits
CORPUS = data/certificates.txt

.PHONY: all check verify mutate bench generate manifest clean
all: $(addprefix build/,$(BIN)) $(addprefix build/san/,$(BIN)) build/bench

build build/san:
	mkdir -p $@

build/%.o: c/%.c $(HEADERS) | build
	$(CC) $(OPT) -c $< -o $@

build/san/%.o: c/%.c $(HEADERS) | build/san
	$(CC) $(SAN) -c $< -o $@

build/verify: $(addprefix build/,$(addsuffix .o,$(UNITS)))
	$(CC) $(OPT) $^ -o $@

build/san/verify: $(addprefix build/san/,$(addsuffix .o,$(UNITS)))
	$(CC) $(SAN) $^ -o $@

build/kernel_test: c/kernel_test.c build/fwht.o
	$(CC) $(OPT) $^ -o $@

build/san/kernel_test: c/kernel_test.c build/san/fwht.o
	$(CC) $(SAN) $^ -o $@

build/limits: tests/limits.c build/arith.o build/sha256.o
	$(CC) $(OPT) $^ -o $@

build/san/limits: tests/limits.c build/san/arith.o build/san/sha256.o
	$(CC) $(SAN) $^ -o $@

build/bench: c/bench.c build/fwht.o
	$(CC) $(OPT) $^ -o $@

generate: | build
	$(PY) python/certify.py --generate build/generated.txt
	mv build/generated.txt $(CORPUS)

verify: all
	$(PY) -W error tests/verify.py

mutate: all
	$(PY) -W error tests/mutate.py

check: verify mutate
	sha256sum -c SHA256SUMS

bench: build/bench
	$(PY) tests/bench.py

manifest:
	git ls-files -z -- . ':!SHA256SUMS' | LC_ALL=C sort -z | xargs -0 sha256sum > SHA256SUMS

clean:
	rm -rf build
