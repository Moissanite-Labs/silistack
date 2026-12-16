export OMP_NUM_THREADS := 1
PYTHON ?= python3
CC ?= cc
STRICT := -std=c11 -Wall -Wextra -Werror -Wpedantic -fno-tree-vectorize
SAN := -O1 -g -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer
SOURCES := native/main.c native/bits.c native/math.c

.PHONY: check python native sanitize bench regenerate clean faults
.NOTPARALLEL:
check: python native sanitize faults bench
	@echo "PASS"

python:
	$(PYTHON) -I -B -W error generate.py --check
	$(PYTHON) -I -B verify.py
	$(PYTHON) -I -O -B verify.py
	$(PYTHON) -I -B -W error verify.py

native: build/verify
	./build/verify check
	./build/verify mutate

sanitize: build/sanitize
	./build/sanitize boundary
	./build/sanitize mutate

faults: | build
	$(PYTHON) -I -B -W error mutate.py $(CC) $(CPPFLAGS) $(CFLAGS) $(STRICT) -O1

bench: build/verify
	./build/verify bench

build/verify: $(SOURCES) Makefile | build
	$(CC) $(CPPFLAGS) $(CFLAGS) $(STRICT) -O3 $(SOURCES) $(LDFLAGS) -o $@

build/sanitize: $(SOURCES) Makefile | build
	$(CC) $(CPPFLAGS) $(CFLAGS) $(STRICT) $(SAN) $(SOURCES) $(LDFLAGS) -o $@

build:
	mkdir -p $@

regenerate:
	$(PYTHON) -I -B -W error generate.py --write

clean:
	rm -f build/verify build/sanitize
	@if test -d build; then rmdir build; fi
