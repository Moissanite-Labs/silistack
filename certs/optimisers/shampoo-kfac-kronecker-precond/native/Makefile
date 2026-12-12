export OMP_NUM_THREADS := 1
STRICT := -march=x86-64 -std=c11 -pedantic-errors -Wall -Wextra -Werror -Wconversion -Wshadow -Wstrict-prototypes
SAN := -O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all -fno-pie -DMUTATION_TESTS
OBJECTS := engine.o scalar.o avx2.o avx512f.o
OPT_OBJS := $(addprefix build/,$(OBJECTS))
SAN_OBJS := $(addprefix build/san/,$(OBJECTS))

.PHONY: check clean
check: build/checked build/engine
	./build/checked
	./build/engine --bench

build/engine: $(OPT_OBJS)
	$(CC) $^ -o $@

build/checked: $(SAN_OBJS)
	$(CC) $(SAN) -no-pie $^ -o $@

$(OPT_OBJS): FLAGS := -O3
$(SAN_OBJS): FLAGS := $(SAN)
build/scalar.o build/san/scalar.o: ISA := -fno-tree-vectorize -fno-tree-slp-vectorize
build/avx2.o build/san/avx2.o: ISA := -mavx2
build/avx512f.o build/san/avx512f.o: ISA := -mavx512f
build/engine.o build/san/engine.o: engine.c
$(filter-out build/engine.o build/san/engine.o,$(OPT_OBJS) $(SAN_OBJS)): kernels.c
$(OPT_OBJS) $(SAN_OBJS): engine.h Makefile
	@mkdir -p $(@D)
	$(CC) $(STRICT) $(FLAGS) $(ISA) -c $(filter %.c,$^) -o $@

clean:
	rm -rf build
