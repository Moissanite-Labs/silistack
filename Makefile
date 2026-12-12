export OMP_NUM_THREADS := 1
export LC_ALL := C
export ASAN_OPTIONS := detect_leaks=1:halt_on_error=1
export UBSAN_OPTIONS := halt_on_error=1
PYTHON := python3
SOURCES := native/engine.c native/kernels.c native/bench.c
HEADERS := native/engine.h native/formula.h
STRICT := -std=c11 -Wall -Wextra -Wpedantic -Werror -pedantic-errors -fno-tree-vectorize
SAN := -O1 -g -fno-omit-frame-pointer -fno-pie -no-pie -fsanitize=address,undefined -fno-sanitize-recover=all
FIXTURE := build/native.txt

.NOTPARALLEL:
.PHONY: check verify native sanitize bench regen clean $(FIXTURE)

check: verify native sanitize bench

verify:
	$(PYTHON) -I -B verify.py
	$(PYTHON) -I -O -B verify.py
	$(PYTHON) -I -B -W error verify.py
	sha256sum -c SHA256SUMS

native: build/engine $(FIXTURE)
	$< --mutate $(FIXTURE)
	$(PYTHON) -I -B -W error proofs/native_inputs.py $< $(FIXTURE)

sanitize: build/engine-san $(FIXTURE)
	$< --mutate $(FIXTURE)
	$(PYTHON) -I -B -W error proofs/native_inputs.py $< $(FIXTURE)

bench: build/engine $(FIXTURE)
	$< --bench $(FIXTURE)

$(FIXTURE): data/native-0.txt data/native-1.txt | build
	cat $^ > $@

build/engine: $(SOURCES) $(HEADERS) Makefile | build
	$(CC) $(STRICT) -O3 $(SOURCES) -o $@

build/engine-san: $(SOURCES) $(HEADERS) Makefile | build
	$(CC) $(STRICT) $(SAN) $(SOURCES) -o $@

build:
	mkdir -p $@

regen:
	$(PYTHON) -I -B -W error verify.py --write

clean:
	$(RM) build/engine build/engine-san $(FIXTURE)
