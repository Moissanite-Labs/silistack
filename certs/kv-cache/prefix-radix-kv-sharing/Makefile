export OMP_NUM_THREADS := 1
CC ?= cc
STRICT := -std=c11 -Wall -Wextra -Werror -Wpedantic
SAN := -O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all -no-pie
SOURCES := $(wildcard native/*.c)
DEPS := $(SOURCES) native/engine.h native/batch.inc Makefile

.PHONY: check generate bench clean sanitize mutations

check: build/verify build/sanitize
	sha256sum -c SHA256SUMS
	./build/verify --bench
	python3 -I -B verify.py --native build/verify
	python3 -I -O -B verify.py --native build/verify
	ASAN_OPTIONS=halt_on_error=1:detect_leaks=1 UBSAN_OPTIONS=halt_on_error=1 ./build/sanitize
	ASAN_OPTIONS=halt_on_error=1:detect_leaks=1 UBSAN_OPTIONS=halt_on_error=1 python3 -I -B -W error verify.py --native build/sanitize
	python3 -I -B -W error mutate.py $(CC) $(STRICT)

build:
	mkdir -p $@

build/verify: $(DEPS) | build
	$(CC) $(STRICT) -O3 $(SOURCES) -o $@

build/sanitize: $(DEPS) | build
	$(CC) $(STRICT) $(SAN) $(SOURCES) -o $@

sanitize: build/sanitize
	ASAN_OPTIONS=halt_on_error=1:detect_leaks=1 UBSAN_OPTIONS=halt_on_error=1 ./build/sanitize

mutations:
	python3 -I -B -W error mutate.py $(CC) $(STRICT)

generate:
	python3 -I -B -W error verify.py --generate

bench: build/verify
	./build/verify --bench

clean:
	rm -rf build
