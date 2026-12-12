export OMP_NUM_THREADS := 1
PYTHON ?= python3
STRICT := -std=c11 -Wall -Wextra -Werror -Wpedantic
OPT := -O3 -fno-tree-vectorize
SAN := -O1 -g -fno-omit-frame-pointer -fsanitize=address,undefined -fno-sanitize-recover=all
NATIVE := native/verify.c native/kernel.inc

.PHONY: check python reproducible native sanitize mutations bench clean
check: reproducible python native sanitize mutations

build:
	mkdir -p $@

build/verify: $(NATIVE) Makefile | build
	$(CC) $(STRICT) $(OPT) native/verify.c -o $@

build/sanitize: $(NATIVE) Makefile | build
	$(CC) $(STRICT) $(SAN) native/verify.c -o $@

reproducible: | build
	sha256sum -c SHA256SUMS
	$(PYTHON) -I -B -W error generate.py build/replay
	cmp SHA256SUMS build/replay/SHA256SUMS
	diff -r data build/replay/data

python:
	$(PYTHON) -I -B verify.py
	$(PYTHON) -I -O -B verify.py
	$(PYTHON) -I -B -W error verify.py

native: build/verify
	$< data/native.jsonl

sanitize: build/sanitize
	ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1 $< data/native.jsonl

mutations: build/verify
	$(PYTHON) -I -B -W error mutations.py $< $(CC) $(STRICT)

bench: build/verify
	$< --bench data/native.jsonl

clean:
	$(RM) -r build
