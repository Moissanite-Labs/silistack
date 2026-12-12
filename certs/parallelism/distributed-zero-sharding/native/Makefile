export OMP_NUM_THREADS := 1
STRICT := -std=c11 -Wall -Wextra -Werror -Wpedantic -fno-tree-vectorize
SAN := -g -O1 -fno-omit-frame-pointer -fsanitize=address,undefined -fno-sanitize-recover=all
SOURCES := verify.c kernels.c

.PHONY: check bench clean
check: build/verify build/sanitize
	./build/verify
	ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1 ./build/sanitize

bench: build/verify
	./build/verify --bench

build/verify: $(SOURCES) kernels.h Makefile | build
	$(CC) $(CFLAGS) $(STRICT) -O3 $(SOURCES) -o $@

build/sanitize: $(SOURCES) kernels.h Makefile | build
	$(CC) $(CFLAGS) $(STRICT) $(SAN) $(SOURCES) -o $@

build:
	mkdir -p $@

clean:
	rm -rf build
