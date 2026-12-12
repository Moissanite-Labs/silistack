CC ?= cc
STRICT = -std=c11 -pedantic-errors -Wall -Wextra -Wconversion -Wshadow -Werror \
         -fno-tree-vectorize -fno-tree-slp-vectorize -fno-lto -I.
SAN = -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer
OPT = -O3
export OMP_NUM_THREADS := 1

.PHONY: check clean
check: build/verify build/sanitised
	./build/verify
	./build/sanitised
	./build/verify --bench

build:
	mkdir -p $@

# Generate one faulty version of each function, then substitute each alone
# into the ordinary bit comparison. A compile failure never counts as a kill.
build/bad-%.c: %.c Makefile | build
	sed -e 's/x\[j\]/(-x[j])/g' -e 's/m == 2/m > 2/g' \
	    -e 's/q\[j\]/(-q[j])/g' $< > $@

build/verify: build/test.o build/scalar.o build/avx2.o build/avx512f.o \
              build/bad-scalar.o build/bad-avx2.o build/bad-avx512f.o
	$(CC) $(STRICT) $(OPT) $^ -o $@

build/sanitised: build/san-test.o build/san-scalar.o build/san-avx2.o build/san-avx512f.o
	$(CC) $(STRICT) $(SAN) -no-pie $^ -o $@

build/test.o build/san-test.o: verify.c
build/scalar.o build/san-scalar.o: scalar.c
build/avx2.o build/avx512f.o build/san-avx2.o build/san-avx512f.o: simd.c
build/bad-scalar.o: build/bad-scalar.c
build/bad-avx2.o build/bad-avx512f.o: build/bad-simd.c

build/test.o: FLAGS += -DTEST_MUTANTS
build/avx2.o build/san-avx2.o build/bad-avx2.o: FLAGS += -mavx2
build/avx512f.o build/san-avx512f.o build/bad-avx512f.o: FLAGS += -mavx512f
build/bad-%.o: FLAGS += -Dscalar=bad_scalar -Davx2=bad_avx2 -Davx512f=bad_avx512f
build/san-%.o: OPT = -O1 -g -fno-pie $(SAN)

build/%.o: kernels.h Makefile | build
	$(CC) $(STRICT) $(OPT) $(FLAGS) -c $(filter %.c,$^) -o $@

clean:
	rm -rf build
