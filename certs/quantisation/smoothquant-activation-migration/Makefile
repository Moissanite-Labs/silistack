CC ?= cc
PYTHON ?= python3
export OMP_NUM_THREADS := 1
STRICT := -std=c11 -Wall -Wextra -Werror -Wpedantic
SAN := -O1 -g -fno-omit-frame-pointer -fsanitize=address,undefined -fno-sanitize-recover=all -no-pie
SRC := $(wildcard native/*.c)
HEADERS := $(wildcard native/*.h native/*.inc)

.PHONY: check python native sanitize bench regenerate clean
check: python native sanitize

python:
	cd data && sha256sum -c SHA256SUMS
	@set -e; for flags in '-I -B' '-I -O -B' '-I -B -W error'; do \
		echo "$(PYTHON) $$flags"; \
		$(PYTHON) $$flags generate.py --check; \
		$(PYTHON) $$flags verify.py; \
		$(PYTHON) $$flags continuous.py; \
	done

regenerate:
	$(PYTHON) -I -B generate.py

build:
	mkdir -p $@

build/verify: $(SRC) $(HEADERS) Makefile | build
	$(CC) $(STRICT) -O3 $(SRC) -o $@

build/sanitize: $(SRC) $(HEADERS) Makefile | build
	$(CC) $(STRICT) $(SAN) $(SRC) -o $@

native: build/verify
	./build/verify

sanitize: build/sanitize
	ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1 ./build/sanitize

bench: build/verify
	./build/verify --bench

clean:
	rm -f build/verify build/sanitize
