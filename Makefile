export OMP_NUM_THREADS := 1
PYTHON ?= python3
STRICT := -std=c11 -Wall -Wextra -Wpedantic -Werror -Wconversion -Wshadow -Wstrict-prototypes
SAN := -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer
scalar_FLAGS := -DKIND=0 -fno-tree-vectorize
avx2_FLAGS := -DKIND=1 -mavx2
avx512_FLAGS := -DKIND=2 -mavx512f
OBJECTS := scalar.o avx2.o avx512.o
KERNELS := $(addprefix build/,$(OBJECTS))
SAFE_KERNELS := $(addprefix build/san/,$(OBJECTS))
HEADERS := native/fixtures.h native/kernels.h
.NOTPARALLEL:
.PHONY: check python native sanitize mutations bench regenerate clean

check: python native sanitize mutations bench

build build/san:
	mkdir -p $@

$(KERNELS): build/%.o: native/kernels.c native/kernels.h Makefile | build
	$(CC) $(STRICT) -O3 $($*_FLAGS) -c $< -o $@

$(SAFE_KERNELS): build/san/%.o: native/kernels.c native/kernels.h Makefile | build/san
	$(CC) $(STRICT) -O1 -g -fno-pie $(SAN) $($*_FLAGS) -c $< -o $@

build/check.o: native/check.c $(HEADERS) Makefile | build
	$(CC) $(STRICT) -O3 -fno-tree-vectorize -c $< -o $@

build/check: build/check.o $(KERNELS)
	$(CC) $^ -o $@

build/sanitized: native/check.c $(HEADERS) $(SAFE_KERNELS) Makefile
	$(CC) $(STRICT) -O1 -g -fno-pie -no-pie $(SAN) $< $(SAFE_KERNELS) -o $@

build/bench: native/bench.c $(HEADERS) $(KERNELS) Makefile
	$(CC) $(STRICT) -O3 $< $(KERNELS) -o $@

python: | build
	$(PYTHON) -I -B generate.py > build/plain
	$(PYTHON) -I -B verify.py >> build/plain
	$(PYTHON) -I -O -B generate.py > build/optimised
	$(PYTHON) -I -O -B verify.py >> build/optimised
	$(PYTHON) -I -B -W error generate.py > build/strict
	$(PYTHON) -I -B -W error verify.py >> build/strict
	cmp build/plain build/optimised
	cmp build/plain build/strict
	cat build/plain
	sha256sum -c SHA256SUMS

native: build/check
	./build/check
	./build/check --fixtures > build/fixtures
	$(PYTHON) -I -B -W error verify.py --native build/fixtures

sanitize: build/sanitized
	ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1 ./build/sanitized

mutations: build/check
	$(PYTHON) -I -B -W error mutate_python.py
	CC="$(CC)" $(PYTHON) -I -B -W error mutate_native.py

bench: build/bench
	./build/bench

regenerate:
	$(PYTHON) -I -B -W error generate.py --write

clean:
	$(RM) $(KERNELS) $(SAFE_KERNELS) build/check.o build/check build/sanitized build/bench
	$(RM) build/plain build/optimised build/strict build/fixtures
	@if test -d build/san; then rmdir build/san; fi
	@if test -d build; then rmdir build; fi
