export OMP_NUM_THREADS := 1
PYTHON ?= python3
STRICT := -std=c11 -Wall -Wextra -Werror -Wpedantic
OPT := -O3 -fno-tree-vectorize
SAN := -O1 -g -fno-omit-frame-pointer -fsanitize=address,undefined -fno-sanitize-recover=all -no-pie
NATIVE := native/main.c $(wildcard native/*.h)

.PHONY: check python native sanitize bench regen clean
.NOTPARALLEL:
.DELETE_ON_ERROR:

check: python native sanitize

build:
	mkdir -p $@

python: | build
	sha256sum --check --strict SHA256SUMS
	sha256sum data/*.jsonl > build/SHA256SUMS
	cmp SHA256SUMS build/SHA256SUMS
	@set -eu; for mode in '-I -B' '-I -O -B' '-I -B -W error'; do \
		echo "$(PYTHON) $$mode"; \
		for family in wy algebra; do \
			$(PYTHON) $$mode produce_$$family.py > build/$$family.jsonl; \
			cmp data/$$family.jsonl build/$$family.jsonl; \
			$(PYTHON) $$mode verify_$$family.py; \
		done; \
		$(PYTHON) $$mode drift.py; \
	done

regen: | build
	$(PYTHON) -I -B -W error produce_wy.py > build/wy.jsonl
	$(PYTHON) -I -B -W error produce_algebra.py > build/algebra.jsonl
	cp build/wy.jsonl build/algebra.jsonl data/
	sha256sum data/*.jsonl > SHA256SUMS

build/verify: $(NATIVE) | build
	$(CC) $(STRICT) $(OPT) native/main.c -o $@

build/verify-san: $(NATIVE) | build
	$(CC) $(STRICT) $(SAN) native/main.c -o $@

native: build/verify
	./build/verify

sanitize: build/verify-san
	ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1 ./build/verify-san

bench: build/verify
	./build/verify --bench

clean:
	rm -rf build
