CC ?= cc
COMMON := -std=c11 -pedantic-errors -Wall -Wextra -Wconversion -Wshadow -Wcast-align -Werror -mpopcnt -fno-tree-vectorize
FAST := $(COMMON) -O3 -fPIC
SAN := $(COMMON) -O1 -g -fno-omit-frame-pointer -fno-pie -no-pie -fsanitize=address,undefined -fno-sanitize-recover=all
FLAGS_scalar :=
FLAGS_avx2 := -DUSE_AVX2 -mavx2
FLAGS_avx512f := -DUSE_AVX512F -mavx512f
BACKENDS := scalar avx2 avx512f
OBJS := $(BACKENDS:%=build/%.o)
SAN_OBJS := $(BACKENDS:%=build/san-%.o)
export OMP_NUM_THREADS := 1

.PHONY: check clean objects library test sanitise mutate bench mutant
check: test sanitise mutate
	$(MAKE) bench

objects: $(OBJS)
library: build/kernels.so

build/kernels.so: $(OBJS)
	$(CC) -shared $^ -o $@

build:
	mkdir -p $@

build/san-%.o: kernels.c kernels.h Makefile | build
	$(CC) $(SAN) $(FLAGS_$*) -c $< -o $@

build/%.o: kernels.c kernels.h Makefile | build
	$(CC) $(FAST) $(FLAGS_$*) -c $< -o $@

build/test: test.c corpus.h kernels.h $(OBJS)
	$(CC) $(FAST) test.c $(OBJS) -o $@

build/test-san: test.c corpus.h kernels.h $(SAN_OBJS)
	$(CC) $(SAN) test.c $(SAN_OBJS) -o $@

build/bench: bench.c corpus.h kernels.h $(OBJS)
	$(CC) $(FAST) bench.c $(OBJS) -o $@

test: build/test
	./$<

sanitise: build/test-san
	ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1 ./$<

mutate: test
	python3 -I -B -W error mutate.py

mutant: $(OBJS)
	$(CC) $(FAST) $(FLAGS_$(BACKEND)) -I. -c build/mutant.c -o build/mutant.o
	$(CC) $(FAST) test.c $(filter-out build/$(BACKEND).o,$(OBJS)) build/mutant.o -o build/mutant

bench: build/bench
	./$<

clean:
	rm -rf build
