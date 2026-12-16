export OMP_NUM_THREADS := 1
PY := python3 -I -B
STRICT := -std=c11 -Wall -Wextra -Werror -Wpedantic
OPT := $(STRICT) -O3
SAN := $(STRICT) -O1 -g -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer -no-pie
OBJECTS := build/check.o build/scalar.o build/packed.o

.PHONY: check data-check python-check native-check sanitize bench mutations regenerate clean
.DELETE_ON_ERROR:

check: data-check python-check native-check sanitize mutations

data-check:
	$(PY) -W error generate.py --check
	sha256sum -c SHA256SUMS

regenerate:
	$(PY) -W error generate.py

build:
	mkdir -p $@

build/scalar.o: OPT += -fno-tree-vectorize
build/%.o: native/%.c native/engine.h Makefile | build
	$(CC) $(OPT) -c $< -o $@

build/verifier: $(OBJECTS)
	$(CC) $^ -o $@

build/sanitized: native/check.c native/scalar.c native/packed.c native/engine.h Makefile | build
	$(CC) $(SAN) $(filter %.c,$^) -o $@

python-check: build/verifier
	./build/verifier --export > build/native.jsonl
	$(PY) verify.py --native build/native.jsonl
	python3 -I -O -B verify.py --native build/native.jsonl
	$(PY) -W error verify.py --native build/native.jsonl

native-check: build/verifier
	./build/verifier

sanitize: build/sanitized
	ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1 ./build/sanitized

mutations: build/verifier
	$(PY) -W error faults.py $(CC) $(STRICT) -O1

bench: build/verifier
	./build/verifier --bench

clean:
	rm -rf build
