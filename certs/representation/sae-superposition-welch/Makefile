export OMP_NUM_THREADS := 1
export CC
STRICT := -std=c11 -Wall -Wextra -Werror -Wpedantic
SOURCE := native/engine.c native/verify.c
DEPS := $(SOURCE) native/engine.h native/vector.inc
CHECKS := data/frames.jsonl data/recovery.jsonl

.PHONY: check clean data-check regenerate bench sanitize
check: data-check build/verify
	python3 -I -B verify.py --native build/verify
	python3 -I -O -B verify.py --native build/verify
	python3 -I -B -W error verify.py --native build/verify
	$(MAKE) --no-print-directory sanitize
	python3 -I -B -W error tests/mutants.py
	$(MAKE) --no-print-directory bench

build:
	mkdir -p build

build/verify: $(DEPS) Makefile | build
	$(CC) $(STRICT) -O3 -fno-tree-vectorize $(SOURCE) -o $@

build/sanitized: $(DEPS) Makefile | build
	$(CC) $(STRICT) -O1 -g -fsanitize=address,undefined -fno-sanitize-recover=all \
	    -fno-omit-frame-pointer -no-pie $(SOURCE) -o $@

sanitize: build/sanitized
	ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1 ./build/sanitized

bench: build/verify
	./build/verify --bench

data-check: | build
	sha256sum --check --strict SHA256SUMS
	sha256sum $(CHECKS) | cmp - SHA256SUMS
	python3 -I -B -W error generate.py build/generated
	cmp data/frames.jsonl build/generated/frames.jsonl
	cmp data/recovery.jsonl build/generated/recovery.jsonl

regenerate:
	python3 -I -B -W error generate.py data
	sha256sum $(CHECKS) > SHA256SUMS

clean:
	rm -rf build
