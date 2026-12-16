.NOTPARALLEL:
export OMP_NUM_THREADS := 1
export WEIGHTS := 0
export PYTHONDONTWRITEBYTECODE := 1
PYTHON ?= python3
STRICT := -std=c11 -O3 -Wall -Wextra -Werror -fno-tree-vectorize
SANITIZERS := -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer
SOURCES := csrc/norm.c csrc/norm.h
SCRIPTS := $(sort $(wildcard src/*.py tests/*.py))

.PHONY: all check test native parity sanitize bench clean regen manifest verify
all: build/libnorm.so build/check

check: verify test sanitize
test: native parity

build:
	mkdir -p $@

build/libnorm.so: $(SOURCES) Makefile | build
	$(CC) $(CPPFLAGS) $(CFLAGS) $(STRICT) -fPIC -shared csrc/norm.c $(LDFLAGS) -o $@

build/check build/bench: build/%: csrc/%.c $(SOURCES) Makefile | build
	$(CC) $(CPPFLAGS) $(CFLAGS) $(STRICT) $< csrc/norm.c $(LDFLAGS) -o $@

build/portable: csrc/check.c $(SOURCES) Makefile | build
	$(CC) $(CPPFLAGS) $(CFLAGS) $(STRICT) -DNS_PORTABLE $< csrc/norm.c $(LDFLAGS) -o $@

build/sanitized: csrc/check.c $(SOURCES) Makefile | build
	$(CC) $(CPPFLAGS) $(CFLAGS) $(STRICT) $(SANITIZERS) $< csrc/norm.c $(LDFLAGS) -o $@

native: build/check build/portable
	./build/check
	./build/portable

parity: build/libnorm.so
	@set -eu; \
	for flags in '-I -B' '-I -O -B' '-I -B -W error'; do \
		echo "$(PYTHON) $$flags"; \
		: > build/run.log; \
		for script in $(SCRIPTS); do \
			$(PYTHON) $$flags "$$script" >> build/run.log; \
		done; \
		cat build/run.log; \
		if [ "$$flags" = '-I -B' ]; then cp build/run.log build/base.log; \
		else cmp build/base.log build/run.log; fi; \
	done

sanitize: build/sanitized
	ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1 ./build/sanitized

bench: build/bench
	./build/bench

regen:
	$(PYTHON) -I -B src/archive.py --write

# Use the index for membership and the working tree for bytes.
manifest: | build
	git ls-files -z -- ':!SHA256SUMS' > build/paths
	xargs -0 sha256sum < build/paths > build/sums
	mv build/sums SHA256SUMS

verify: | build
	sha256sum -c SHA256SUMS
	@if [ -e .git ]; then \
		git ls-files -- ':!SHA256SUMS' > build/paths && \
		cut -c67- SHA256SUMS | cmp build/paths -; \
	fi

clean:
	$(RM) build/check build/portable build/libnorm.so build/sanitized build/bench \
		build/base.log build/run.log build/paths build/sums
