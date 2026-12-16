export OMP_NUM_THREADS := 1
PYTHON := python3
STRICT := -std=c11 -Wall -Wextra -Werror -Wpedantic -fno-tree-vectorize
SAN := -O1 -g -fno-omit-frame-pointer -fsanitize=address,undefined -fno-sanitize-recover=all -fno-pie -no-pie
SOURCES := native/verify.c native/kernels.h
SUITES := matrices spectra rounding

.PHONY: check python-check native-check sanitize bench regenerate clean
check: python-check native-check sanitize

python-check: | build
	sha256sum --strict -c SHA256SUMS
	sha256sum data/*.jsonl | cmp - SHA256SUMS
	@set -eu; for flags in '-I -B' '-I -O -B' '-I -B -W error'; do \
	    echo "$(PYTHON) $$flags"; \
	    for suite in $(SUITES); do \
	        $(PYTHON) $$flags generate_$$suite.py build/$$suite.jsonl; \
	        cmp data/$$suite.jsonl build/$$suite.jsonl; \
	        $(PYTHON) $$flags verify_$$suite.py > build/$$suite.out; \
	        cat build/$$suite.out; \
	        if test "$$flags" = '-I -B'; then \
	            cp build/$$suite.out build/$$suite.baseline; \
	        else \
	            cmp build/$$suite.baseline build/$$suite.out; \
	        fi; \
	    done; \
	done

build:
	mkdir -p build

build/verify: $(SOURCES) Makefile | build
	$(CC) $(STRICT) -O3 native/verify.c -o $@

build/sanitize: $(SOURCES) Makefile | build
	$(CC) $(STRICT) $(SAN) native/verify.c -o $@

native-check: build/verify
	./build/verify

sanitize: build/sanitize
	ASAN_OPTIONS=halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1 ./build/sanitize

bench: build/verify
	./build/verify --bench

regenerate:
	@set -eu; for suite in $(SUITES); do $(PYTHON) -I -B -W error generate_$$suite.py; done
	sha256sum data/*.jsonl > SHA256SUMS

clean:
	rm -rf build
