export OMP_NUM_THREADS := 1
export LC_ALL := C
PYTHON := python3 -I -B -W error
STRICT := -std=c11 -Wall -Wextra -Wpedantic -Werror -Wconversion -Wshadow -fno-tree-vectorize
SAN := -O1 -g -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer -fno-pie
OBJECTS := check.o scalar.o avx2.o avx512.o
FAST := $(addprefix build/,$(OBJECTS))
CHECKED := $(addprefix build/san/,$(OBJECTS))

.NOTPARALLEL:
.PHONY: check verify sanitize mutations bench clean
check: verify sanitize mutations bench

verify: build/verify
	./build/verify
	$(PYTHON) oracle.py

sanitize: build/san/verify
	ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1 ./build/san/verify
	ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1 $(PYTHON) oracle.py --san-input

mutations: build/verify
	$(PYTHON) mutate.py $(CC) $(STRICT) -O3

bench: build/verify
	./build/verify --bench

build/verify: $(FAST)
	$(CC) $^ -o $@

build/san/verify: $(CHECKED)
	$(CC) $(SAN) -no-pie $^ -o $@

$(FAST): OPT := -O3
$(CHECKED): OPT := $(SAN)
$(FAST) $(CHECKED): kernel.h Makefile | build/san

build/check.o build/san/check.o: check.c
	$(CC) $(STRICT) $(OPT) -c check.c -o $@

build/avx2.o build/san/avx2.o: ISA := -DSIMD -mavx2
build/avx512.o build/san/avx512.o: ISA := -DSIMD -mavx512f
$(filter-out %/check.o,$(FAST) $(CHECKED)): kernel.c lanes.h
	$(CC) $(STRICT) $(OPT) $(ISA) -DKERNEL=$(@F:.o=) -c kernel.c -o $@

build/san:
	mkdir -p $@

clean:
	$(RM) -r build
