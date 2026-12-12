.DEFAULT_GOAL := check
.DELETE_ON_ERROR:
export OMP_NUM_THREADS := 1
PYTHON := python3
STRICT := -std=c11 -pedantic-errors -Wall -Wextra -Werror -Wconversion -Wshadow
SAN := -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer
KERNELS := scalar avx2 avx512f
OPT := $(KERNELS:%=build/opt/%.o)
CHECKED := $(KERNELS:%=build/san/%.o)
HEADERS := $(wildcard native/*.h)
SOURCES := .gitignore LICENSE Makefile README.md certificate.json generate.py verify.py \
           $(sort $(wildcard native/*.[ch] tests/*.py))

.PHONY: check proofs native-check mutations benchmark regenerate clean
check: proofs native-check
	$(MAKE) mutations
	$(MAKE) benchmark

# Recreate the document in each interpreter mode without touching the original.
proofs: | build
	@set -eu; for flags in '-I -B' '-I -O -B' '-I -B -W error'; do \
	    echo "$(PYTHON) $$flags"; \
	    $(PYTHON) $$flags generate.py --output build/certificate.json; \
	    $(PYTHON) $$flags verify.py build/certificate.json; \
	    cmp certificate.json build/certificate.json; \
	done
	sha256sum $(SOURCES) > build/SHA256SUMS
	cmp SHA256SUMS build/SHA256SUMS
	sha256sum --check --strict SHA256SUMS

regenerate:
	$(PYTHON) -I -B -W error generate.py --output certificate.json
	$(PYTHON) -I -B -W error verify.py
	sha256sum $(SOURCES) > SHA256SUMS

build build/opt build/san:
	mkdir -p $@

build/opt/scalar.o build/san/scalar.o: ISA := -fno-tree-vectorize
build/opt/avx2.o build/san/avx2.o: ISA := -mavx2
build/opt/avx512f.o build/san/avx512f.o: ISA := -mavx512f

build/opt/%.o: native/%.c $(HEADERS) Makefile | build/opt
	$(CC) $(STRICT) -O3 $(ISA) -c $< -o $@

build/san/%.o: native/%.c $(HEADERS) Makefile | build/san
	$(CC) $(STRICT) -O1 -g $(SAN) -fno-pie $(ISA) -c $< -o $@

build/opt/check build/opt/sweep build/opt/bench: build/opt/%: build/opt/%.o $(OPT)
	$(CC) $^ -o $@

build/san/check build/san/sweep: build/san/%: build/san/%.o $(CHECKED)
	$(CC) $(SAN) -no-pie $^ -o $@

build/vectors.dat: tests/vectors.py generate.py Makefile | build
	$(PYTHON) -I -B -W error $< $@

native-check: export ASAN_OPTIONS := detect_leaks=1:halt_on_error=1
native-check: export UBSAN_OPTIONS := halt_on_error=1
native-check: build/opt/check build/san/check build/opt/sweep build/san/sweep build/vectors.dat
	build/opt/check < build/vectors.dat
	build/opt/sweep
	build/san/check < build/vectors.dat
	build/san/sweep

mutations: build/opt/check build/vectors.dat
	$(PYTHON) -I -B -W error tests/mutate_python.py
	$(PYTHON) -I -B -W error tests/mutate_native.py $(CC) $(STRICT)

benchmark: build/opt/bench
	build/opt/bench

clean:
	$(RM) -r build
