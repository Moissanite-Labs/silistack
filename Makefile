export OMP_NUM_THREADS := 1
export WEIGHTS := 0
export PYTHONDONTWRITEBYTECODE := 1

PYTHON ?= python3
CFLAGS ?= -O3 -std=c11 -Wall -Wextra -Werror
KERNEL_FLAGS ?= -fno-tree-vectorize
VERIFIER := csrc/verify.c csrc/polar.c csrc/product.c csrc/optimizer.c
SCRIPTS := verify.py tests/mutations.py tests/corruptions.py

.NOTPARALLEL:
.PHONY: all verify regenerate test adversarial parity bench check hashes manifest clean

all: build/verify build/libkernels.so

build:
	mkdir -p $@

build/verify: $(VERIFIER) csrc/records.h Makefile | build
	$(CC) $(CPPFLAGS) $(CFLAGS) $(VERIFIER) $(LDFLAGS) -lm -o $@

build/libkernels.so: csrc/kernels.c csrc/kernels.h Makefile | build
	$(CC) $(CPPFLAGS) $(CFLAGS) $(KERNEL_FLAGS) -fPIC -shared $< $(LDFLAGS) -o $@

verify: build/verify
	$(PYTHON) -I -B verify.py

regenerate: build/verify
	$(PYTHON) -I -B verify.py --write

test: all
	$(PYTHON) -I -B -m unittest discover -s tests

adversarial: all
	$(PYTHON) -I -B tests/mutations.py
	$(PYTHON) -I -B tests/corruptions.py

parity: all
	@set -eu; for flags in '-I -B' '-I -O -B' '-I -B -W error'; do \
		echo "$(PYTHON) $$flags"; \
		for module in src/certs/*.py; do $(PYTHON) $$flags "$$module"; done; \
		$(PYTHON) $$flags -m unittest discover -s tests; \
		for script in $(SCRIPTS) bench.py; do $(PYTHON) $$flags "$$script"; done; \
	done

bench: build/libkernels.so
	$(PYTHON) -I -B bench.py

hashes:
	sha256sum --strict --check SHA256SUMS

check: hashes parity

# Stage additions before refreshing the manifest. Its own digest is excluded.
manifest:
	@git ls-files -z -- . ':!SHA256SUMS' | xargs -0 sha256sum > SHA256SUMS

clean:
	rm -rf build
