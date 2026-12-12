.NOTPARALLEL:
.DELETE_ON_ERROR:
export OMP_NUM_THREADS := 1
export WEIGHTS := 0
export PYTHONDONTWRITEBYTECODE := 1

PYTHON ?= python3
CFLAGS ?=
STRICT := -std=c11 -O3 -Wall -Wextra -Werror -pedantic
COMPILE = $(CC) $(CPPFLAGS) $(CFLAGS) $(STRICT) -Icsrc
SAN := -fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all -no-pie
SCRIPTS := src/microscale.py src/certify.py tests/test_exact.py tests/test_native.py tests/adversarial.py
DATA := data/lattice.tsv data/blocks.tsv

.PHONY: all check test verify sanitize bench clean regenerate hashes integrity

all: build/verify build/libmx.so build/bench

build:
	mkdir -p $@

build/verify: csrc/verify.c | build
	$(COMPILE) $< -o $@

build/libmx.so: csrc/dot.c csrc/dot.h | build
	$(COMPILE) -fPIC -shared $< -o $@

build/bench: csrc/bench.c csrc/dot.c csrc/dot.h | build
	$(COMPILE) csrc/bench.c csrc/dot.c -o $@

build/verify-san: csrc/verify.c | build
	$(COMPILE) $(SAN) $< -o $@

build/native-san build/scalar-san: tests/native.c csrc/dot.c csrc/dot.h | build
	$(COMPILE) $(SAN) $(if $(findstring scalar,$@),-DMX_SCALAR_ONLY) tests/native.c csrc/dot.c -o $@

verify: build/verify
	$(PYTHON) -I -B src/certify.py
	build/verify $(DATA)

test: build/verify build/libmx.so
	build/verify $(DATA)
	@set -eu; tmp=$$(mktemp -d build/parity.XXXXXX); trap 'rm -rf "$$tmp"' EXIT; \
	for flags in '-I -B' '-I -O -B' '-I -B -W error'; do \
		echo "$(PYTHON) $$flags"; \
		for script in $(SCRIPTS); do \
			ref="$$tmp/$${script##*/}"; \
			$(PYTHON) $$flags "$$script" > "$$tmp/current"; \
			cat "$$tmp/current"; \
			if test -f "$$ref"; then cmp "$$ref" "$$tmp/current"; \
			else cp "$$tmp/current" "$$ref"; fi; \
		done; \
	done

sanitize: build/verify-san build/native-san build/scalar-san
	build/verify-san $(DATA)
	build/native-san
	build/scalar-san

bench: build/bench
	build/bench

check: integrity test sanitize

regenerate:
	$(PYTHON) -I -B src/certify.py --write

# The manifest cannot contain its own digest. Only tracked files enter the list.
hashes:
	git ls-files -z -- . ':!SHA256SUMS' | LC_ALL=C sort -z | xargs -0 sha256sum > SHA256SUMS

integrity:
	sha256sum -c --strict SHA256SUMS
	@if test -e .git; then \
		git ls-files -z -- . ':!SHA256SUMS' | LC_ALL=C sort -z | xargs -0 sha256sum | cmp - SHA256SUMS; \
	fi

clean:
	rm -rf build
