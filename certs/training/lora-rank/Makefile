PYTHON ?= python3
CC ?= cc
CFLAGS ?= -O3 -std=c11 -Wall -Wextra -Werror -fno-tree-vectorize
export OMP_NUM_THREADS := 1

.PHONY: all verify test check bench regenerate manifest checksums clean

all: build/liblora.so

build/liblora.so: csrc/lora.c csrc/lora.h Makefile
	mkdir -p build
	$(CC) $(CPPFLAGS) $(CFLAGS) -fPIC -shared csrc/lora.c $(LDFLAGS) -o $@

verify:
	$(PYTHON) -I -B verify.py

test: all
	$(PYTHON) -I -B -m unittest discover -s tests

check: checksums all
	@set -e; for mode in '-I -B' '-I -O -B' '-I -B -W error'; do \
		echo "$(PYTHON) $$mode"; \
		$(PYTHON) $$mode verify.py; \
		$(PYTHON) $$mode bench.py; \
		$(PYTHON) $$mode -m unittest discover -s tests; \
	done

bench: all
	$(PYTHON) -I -B bench.py --measure

regenerate:
	$(PYTHON) -I -B verify.py --write

# A digest cannot include itself. Use the index as the list of public files.
manifest:
	@git rev-parse --is-inside-work-tree >/dev/null
	git ls-files -z -- ':!SHA256SUMS' | LC_ALL=C sort -z | xargs -0 sha256sum > SHA256SUMS

checksums:
	sha256sum --check --strict SHA256SUMS
	@if test -e .git; then \
		git ls-files -z -- ':!SHA256SUMS' | LC_ALL=C sort -z | xargs -0 sha256sum | cmp - SHA256SUMS; \
	fi

clean:
	rm -f build/liblora.so
