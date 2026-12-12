export OMP_NUM_THREADS := 1
PYTHON := python3
STRICT := -std=c11 -pedantic-errors -Wall -Wextra -Werror -Wshadow -Wconversion \
          -Wstrict-prototypes -Wmissing-prototypes -Inative
SAN := -O1 -g -fsanitize=address,undefined -fno-sanitize-recover=all \
       -fno-omit-frame-pointer -fno-pie
ISA_scalar := -fno-tree-vectorize
ISA_avx2 := -mavx2
ISA_avx512 := -mavx512f -mno-avx512bw -mno-avx512dq -mno-avx512vl
HEADERS := $(wildcard native/*.h tests/*.h)
KERNELS := scalar avx2 avx512
FAST := $(addprefix build/,$(addsuffix .o,$(KERNELS)))
CHECKED := $(addprefix build/san/,$(addsuffix .o,$(KERNELS)))

.PHONY: check exact native-check mutations benchmark clean
.NOTPARALLEL: check
check: exact native-check mutations benchmark

# Regenerate outside the tracked tree in every mode, including the manifest.
define replay
	$(PYTHON) $(1) certify.py --generate build/$(2)
	$(PYTHON) $(1) certify.py --verify .
	cmp SHA256SUMS build/$(2)/SHA256SUMS
	diff -r certificates build/$(2)/certificates
endef

exact: | build
	$(call replay,-I -B,isolated)
	$(call replay,-I -O -B,optimised)
	$(call replay,-I -B -W error,warnings)
	sha256sum -c SHA256SUMS

build build/san:
	mkdir -p $@

build/%.o: native/%.c $(HEADERS) Makefile | build
	$(CC) $(STRICT) -O3 $(ISA_$*) -c $< -o $@

build/san/%.o: native/%.c $(HEADERS) Makefile | build/san
	$(CC) $(STRICT) $(SAN) $(ISA_$*) -c $< -o $@

build/check.o: tests/check.c $(HEADERS) Makefile | build
	$(CC) $(STRICT) -O3 -c $< -o $@

build/check: build/check.o $(FAST)
	$(CC) $(STRICT) -O3 $^ -o $@

build/san/check.o: tests/check.c $(HEADERS) Makefile | build/san
	$(CC) $(STRICT) $(SAN) -c $< -o $@

build/san/check: build/san/check.o $(CHECKED)
	$(CC) $(STRICT) $(SAN) -no-pie $^ -o $@

build/vectors.txt: tests/vectors.py certificates/quantisation.json certificates/binary32.json | build
	$(PYTHON) -I -B -W error $< > $@.tmp
	mv $@.tmp $@

native-check: build/check build/san/check build/vectors.txt
	build/check < build/vectors.txt
	ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1 build/san/check < build/vectors.txt

mutations: build/check build/san/check build/vectors.txt
	$(PYTHON) -I -B -W error tests/mutants.py build "$(CC)" "$(STRICT) -O3" \
	    "$(ISA_scalar)" "$(ISA_avx2)" "$(ISA_avx512)"
	$(PYTHON) -I -B -W error tests/mutants.py build/san "$(CC)" "$(STRICT) $(SAN) -no-pie" \
	    "$(ISA_scalar)" "$(ISA_avx2)" "$(ISA_avx512)"

build/benchmark: tests/benchmark.c $(FAST)
	$(CC) $(STRICT) -O3 $^ -o $@

benchmark: build/benchmark
	build/benchmark

clean:
	rm -rf build
