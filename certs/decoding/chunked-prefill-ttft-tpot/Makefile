export OMP_NUM_THREADS := 1
PYTHON := python3
STRICT := -std=c11 -Wall -Wextra -Werror -Wpedantic -fno-tree-vectorize
SAN := -O1 -g -fsanitize=address,undefined -fno-sanitize-recover=all \
       -fno-omit-frame-pointer -fno-pie -no-pie
SRC := native/engine.c native/verify.c
DEPS := $(SRC) native/engine.h Makefile

.PHONY: check regen reproduce python-check native-check sanitize bench clean
check: reproduce python-check native-check sanitize

build:
	mkdir -p $@

regen:
	$(PYTHON) -I -B -W error python/generate.py .

reproduce: | build
	sha256sum -c SHA256SUMS
	$(PYTHON) -I -B -W error python/generate.py build/regenerated
	cmp SHA256SUMS build/regenerated/SHA256SUMS
	diff -qr data build/regenerated/data

python-check:
	$(PYTHON) -I -B python/verify.py
	$(PYTHON) -I -O -B python/verify.py
	$(PYTHON) -I -B -W error python/verify.py

build/verify: $(DEPS) | build
	$(CC) $(STRICT) -O3 $(SRC) -o $@

build/verify-san: $(DEPS) | build
	$(CC) $(STRICT) $(SAN) $(SRC) -o $@

native-check: build/verify
	./build/verify data/native.jsonl

sanitize: build/verify-san
	ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1 \
	  ./build/verify-san data/native.jsonl

bench: build/verify
	./build/verify --bench

clean:
	$(RM) -r build
