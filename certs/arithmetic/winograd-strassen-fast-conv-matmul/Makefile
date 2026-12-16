.DELETE_ON_ERROR:
export OMP_NUM_THREADS := 1
PY := python3 -I -B
STRICT := -std=c11 -pedantic-errors -Wall -Wextra -Werror -Wshadow -Wconversion \
          -Wstrict-prototypes -Wformat=2 -Wundef -Inative
OPT := -O3
SAN := -O1 -g -fsanitize=address,undefined -fno-sanitize-recover=all \
       -fno-omit-frame-pointer -fno-pie -no-pie
scalar := -DLANES=1 -fno-tree-vectorize
avx2 := -DLANES=8 -mavx2
avx512 := -DLANES=16 -mavx512f
OBJECTS := check.o scalar.o avx2.o avx512.o

.PHONY: check proofs regenerate native mutations bench clean
check: proofs native mutations
	OMP_NUM_THREADS=1 build/opt/check build/corpus.bin --bench

proofs:
	@set -e; for mode in "-I -B" "-I -O -B" "-I -B -W error"; do \
	    echo "python3 $$mode"; \
	    python3 $$mode proofs/generate.py; \
	    python3 $$mode proofs/verify.py --compare build/regenerated; \
	    cmp SHA256SUMS build/regenerated/SHA256SUMS; \
	done
	sha256sum --check --strict SHA256SUMS
	$(PY) -W error tests/exactness.py

regenerate:
	$(PY) proofs/generate.py --output .

build/corpus.bin: tests/corpus.py proofs/codec.py proofs/strassen.py $(wildcard certificates/*.json)
	$(PY) -W error tests/corpus.py

build/opt build/san:
	mkdir -p $@

build/opt/%.o: native/%.c native/kernels.h Makefile | build/opt
	$(CC) $(STRICT) $(OPT) -c $< -o $@
build/san/%.o: native/%.c native/kernels.h Makefile | build/san
	$(CC) $(STRICT) $(SAN) -c $< -o $@
build/opt/%.o: native/kernels.c native/kernels.h Makefile | build/opt
	$(CC) $(STRICT) $(OPT) $($*) -c $< -o $@
build/san/%.o: native/kernels.c native/kernels.h Makefile | build/san
	$(CC) $(STRICT) $(SAN) $($*) -c $< -o $@

build/opt/check: $(addprefix build/opt/,$(OBJECTS))
	$(CC) $(OPT) $^ -o $@
build/san/check: $(addprefix build/san/,$(OBJECTS))
	$(CC) $(SAN) $^ -o $@

native: build/corpus.bin build/opt/check build/san/check
	ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1 build/san/check build/corpus.bin
	build/opt/check build/corpus.bin

mutations: build/corpus.bin build/opt/check
	$(PY) -W error tests/python_mutations.py
	$(PY) -W error tests/native_mutations.py $(CC) $(STRICT) $(OPT)

bench: build/corpus.bin build/opt/check
	OMP_NUM_THREADS=1 build/opt/check build/corpus.bin --bench

clean:
	$(RM) -r build
