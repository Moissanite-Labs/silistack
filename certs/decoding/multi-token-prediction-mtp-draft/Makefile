export OMP_NUM_THREADS := 1
PYTHON ?= python3
STRICT := -std=c11 -Wall -Wextra -Werror -Wpedantic -fno-tree-vectorize
SAN := -O1 -g -fno-omit-frame-pointer -fsanitize=address,undefined -fno-sanitize-recover=all -no-pie
NATIVE := native/engine.c native/verify.c
PYTESTS := generate.py verify.py training.py tests/roofline.py tests/rounding.py tests/differential.py tests/mutations.py

.PHONY: check native python sanitize bench regenerate clean
check: native python sanitize
	@echo "PASS make check (OMP_NUM_THREADS=$(OMP_NUM_THREADS))"

build:
	mkdir -p $@

build/mtp: $(NATIVE) native/engine.h Makefile | build
	$(CC) $(STRICT) -O3 $(NATIVE) -o $@

build/rounding: tests/rounding.c Makefile | build
	$(CC) $(STRICT) -O2 $< -o $@

build/mtp-san: $(NATIVE) native/engine.h Makefile | build
	$(CC) $(STRICT) $(SAN) $(NATIVE) -o $@

build/rounding-san: tests/rounding.c Makefile | build
	$(CC) $(STRICT) $(SAN) $< -o $@

native: build/mtp build/rounding
	./build/mtp
	./build/rounding

python: build/mtp
	cd data && sha256sum -c SHA256SUMS
	@set -eu; for flags in '-I -B' '-I -O -B' '-I -B -W error'; do \
		echo "$(PYTHON) $$flags"; \
		for test in $(PYTESTS); do $(PYTHON) $$flags "$$test"; done; \
	done

sanitize: build/mtp-san build/rounding-san
	ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1 ./build/mtp-san
	ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1 ./build/rounding-san

bench: build/mtp
	./build/mtp --bench

regenerate:
	$(PYTHON) -I -B -W error generate.py --write

clean:
	rm -rf build
