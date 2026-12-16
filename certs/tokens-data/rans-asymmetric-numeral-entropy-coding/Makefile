override export OMP_NUM_THREADS := 1
export CC
PYTHON ?= python3
STRICT := -std=c11 -Wall -Wextra -Wpedantic -Werror -pedantic-errors
SAN := -O1 -g -fno-omit-frame-pointer -fno-sanitize-recover=all -fsanitize=address,undefined -fno-pie
UNITS := replay scalar avx2 avx512
OBJECTS := $(addsuffix .o,$(addprefix build/,$(UNITS)))
SAN_OBJECTS := $(addsuffix .o,$(addprefix build/san/,$(UNITS)))
CORPUS := build/corpus.bin

.NOTPARALLEL:
.DELETE_ON_ERROR:
.PHONY: check python native sanitize mutations bench corpus clean generate

check: python native sanitize mutations bench

generate:
	$(PYTHON) -I -B -W error generate.py

python:
	sha256sum --check SHA256SUMS
	@set -e; for flags in '-I -B' '-I -O -B' '-I -B -W error'; do \
	    echo "$(PYTHON) $$flags"; \
	    $(PYTHON) $$flags generate.py --check; \
	    $(PYTHON) $$flags verify.py; \
	    $(PYTHON) $$flags tests/python_mutations.py; \
	done

build build/san:
	mkdir -p $@

# Always regenerate before replay, even when a previous corpus is present.
corpus: | build
	$(PYTHON) -I -B -W error tests/vectors.py $(CORPUS)
	sha256sum --check tests/corpus.sha256

build/scalar.o build/san/scalar.o: ISA := -fno-tree-vectorize
build/avx2.o build/san/avx2.o: ISA := -mavx2
build/avx512.o build/san/avx512.o: ISA := -mavx512f

build/%.o: native/%.c native/kernels.h native/internal.h Makefile | build
	$(CC) $(STRICT) -O3 $(ISA) -c $< -o $@

build/san/%.o: native/%.c native/kernels.h native/internal.h Makefile | build/san
	$(CC) $(STRICT) $(SAN) $(ISA) -c $< -o $@

build/replay: $(OBJECTS)
	$(CC) $^ -o $@

build/san/replay: $(SAN_OBJECTS)
	$(CC) $(SAN) -no-pie $^ -o $@

native: build/replay corpus
	./build/replay $(CORPUS)

sanitize: build/san/replay corpus
	ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1 ./build/san/replay $(CORPUS)

mutations: build/replay build/san/replay corpus
	$(PYTHON) -I -B -W error tests/native_mutations.py
	$(PYTHON) -I -B -W error tests/native_mutations.py --sanitizers='$(SAN) -no-pie'

bench: build/replay corpus
	./build/replay --bench $(CORPUS)

clean:
	rm -f $(OBJECTS) $(SAN_OBJECTS) build/replay build/san/replay $(CORPUS)
	rm -f $(patsubst data/%.hex,build/frames/%,$(wildcard data/*.rans.hex))
