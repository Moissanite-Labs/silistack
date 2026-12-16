export OMP_NUM_THREADS := 1
export WEIGHTS := 0
PYTHON := python3
STRICT := -O3 -fno-tree-vectorize -std=c11 -Wall -Wextra -Werror
LIBS := build/kernels.so build/scalar.so
MODES := "-I -B" "-I -O -B" "-I -B -W error"

.PHONY: all check test verify adversarial bench data clean hashes
.NOTPARALLEL:
all: $(LIBS)

build/%.so: csrc/kernels.c csrc/kernels.h Makefile
	mkdir -p build
	$(CC) $(CPPFLAGS) $(CFLAGS) $(STRICT) $(if $(filter scalar,$*),-DTC_SCALAR_ONLY) -fPIC -shared $< -o $@

check: all
	@set -e; for flags in $(MODES); do \
		echo "$(PYTHON) $$flags"; \
		$(PYTHON) $$flags src/records.py; \
		$(PYTHON) $$flags -m unittest discover -s tests; \
		$(PYTHON) $$flags tests/bench.py; \
		$(PYTHON) $$flags tests/mutations.py; \
		$(PYTHON) $$flags tests/corruptions.py; \
	done
	sha256sum -c SHA256SUMS

test: all
	$(PYTHON) -I -B -m unittest discover -s tests -v

verify:
	$(PYTHON) -I -B src/records.py

adversarial:
	$(PYTHON) -I -B tests/mutations.py
	$(PYTHON) -I -B tests/corruptions.py

bench: all
	$(PYTHON) -I -B tests/bench.py --time

data:
	$(PYTHON) -I -B src/records.py --generate

hashes:
	git ls-files -z -- ':!SHA256SUMS' | xargs -0 sha256sum > SHA256SUMS

clean:
	rm -f $(LIBS)
