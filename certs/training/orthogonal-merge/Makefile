export OMP_NUM_THREADS := 1
PYTHON ?= python3
STRICT := -O3 -std=c11 -Wall -Wextra -Werror -fPIC -shared
LIBS := build/libblocks.so build/libcert.so
SUITE := tools/generate.py tools/verify.py tests/test_exact.py tests/test_fixed.py \
         tests/test_records.py tests/mutations.py tests/corruptions.py

.NOTPARALLEL:
.PHONY: all verify test check bench clean manifest checksums

all: $(LIBS)

build:
	mkdir -p $@

build/lib%.so: csrc/%.c csrc/%.h | build
	$(CC) $(CPPFLAGS) $(STRICT) $(CFLAGS) $< $(LDFLAGS) -o $@

build/libscalar.so: csrc/blocks.c csrc/blocks.h | build
	$(CC) $(CPPFLAGS) $(STRICT) $(CFLAGS) -DOM_SCALAR_ONLY $< $(LDFLAGS) -o $@

verify: all
	$(PYTHON) -I -B tools/generate.py
	$(PYTHON) -I -B tools/verify.py

test: all
	@set -e; for script in $(SUITE); do $(PYTHON) -I -B "$$script"; done

bench: all
	$(PYTHON) -I -B tools/bench.py

check: checksums all build/libscalar.so
	@set -e; for mode in '-I -B' '-I -O -B' '-I -B -W error'; do \
	    echo "Running $(PYTHON) $$mode"; \
	    for script in src/*.py $(SUITE) tools/bench.py; do \
	        $(PYTHON) $$mode "$$script"; \
	    done; \
	    echo "Repeating native tests with the scalar-only build"; \
	    OM_LIB=build/libscalar.so $(PYTHON) $$mode tests/test_fixed.py; \
	done

# The manifest covers all indexed paths except itself.
manifest:
	git ls-files -z -- ':!SHA256SUMS' | xargs -0 sha256sum > SHA256SUMS

checksums:
	sha256sum --check --strict SHA256SUMS
	@if test -e .git; then \
	    git ls-files -z -- ':!SHA256SUMS' | xargs -0 sha256sum | cmp - SHA256SUMS; \
	fi

clean:
	rm -f $(LIBS) build/libscalar.so
