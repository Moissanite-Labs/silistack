CC = gcc
PYTHON = python3 -I -B -W error
# Ask GCC to collect its own temporary storage more often during compilation.
GGC_FLAGS ?= --param=ggc-min-expand=10 --param=ggc-min-heapsize=8192
FLAGS = -std=c11 -Wall -Wextra -Werror $(GGC_FLAGS)
SAN = -O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all -no-pie
HEADERS = $(wildcard c/*.h)
export OMP_NUM_THREADS = 1
export CUDA_VISIBLE_DEVICES =
export TMPDIR = $(CURDIR)/build/tmp
export ASAN_OPTIONS = detect_leaks=1:halt_on_error=1
export UBSAN_OPTIONS = halt_on_error=1

.NOTPARALLEL:
.PHONY: all verify audit benchmark corpus check drift manifest clean
all: build/verify build/sanitize

build/tmp:
	mkdir -p $@

build/verify: c/main.c $(HEADERS) Makefile | build/tmp
	$(CC) $(FLAGS) -O3 $< -o $@

build/sanitize: c/main.c $(HEADERS) Makefile | build/tmp
	$(CC) $(FLAGS) $(SAN) $< -o $@

corpus: | build/tmp
	$(PYTHON) python/verify.py --generate data/certificates.txt

verify: all
	$(PYTHON) tests/parity.py

audit: all
	$(PYTHON) tests/audit.py

benchmark: build/verify
	$(PYTHON) tests/benchmark.py

drift:
	$(PYTHON) python/drift.py

check: verify audit drift
	sha256sum -c SHA256SUMS

manifest:
	git ls-files -z -- ':!SHA256SUMS' | LC_ALL=C sort -z | xargs -0 sha256sum > SHA256SUMS

clean:
	rm -rf build
