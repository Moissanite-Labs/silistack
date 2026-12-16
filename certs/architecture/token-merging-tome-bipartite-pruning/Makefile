export OMP_NUM_THREADS := 1
export ASAN_OPTIONS := detect_leaks=1:halt_on_error=1
export UBSAN_OPTIONS := halt_on_error=1
PYTHON ?= python3
PY := $(PYTHON) -I -B -W error
STRICT := -std=c11 -Wall -Wextra -Werror -Wpedantic -ffp-contract=off -fno-tree-vectorize
OPT := -O3
SAN := -O1 -g -fno-omit-frame-pointer -fsanitize=address,undefined -fno-sanitize-recover=all -fno-pie -no-pie
OBJECTS := main.o precision.o cascade.o scalar.o avx2.o avx512.o
ORACLE := proofs.py tables.py precision.py verify.py
CERTS := certificates/merging.json certificates/rounding.json certificates/tables.json SHA256SUMS

.NOTPARALLEL:
.PHONY: check python-check regenerate native-check sanitize bench mutations clean
check: python-check native-check sanitize mutations bench

python-check: | build
	@set -e; for flags in '-I -B' '-I -O -B' '-I -B -W error'; do \
	    echo "$(PYTHON) $$flags"; \
	    $(PYTHON) $$flags verify.py --emit; \
	    $(PYTHON) $$flags independent.py; \
	done
	sha256sum -c SHA256SUMS

regenerate:
	$(PY) verify.py --write

build build/opt build/san:
	mkdir -p $@

build/corpus.bin: $(ORACLE) $(CERTS) | build
	$(PY) verify.py --emit

build/opt/%: FLAGS = $(OPT)
build/san/%: FLAGS = $(SAN)
build/opt/%.o: native/%.c native/engine.h Makefile | build/opt
	$(CC) $(CFLAGS) $(STRICT) $(FLAGS) -c $< -o $@
build/san/%.o: native/%.c native/engine.h Makefile | build/san
	$(CC) $(CFLAGS) $(STRICT) $(FLAGS) -c $< -o $@

define kernel
build/opt/$(1).o: native/kernel.c native/lanes.h native/engine.h Makefile | build/opt
	$$(CC) $$(CFLAGS) $$(STRICT) $$(OPT) -DWIDTH=$(2) $(3) -c $$< -o $$@
build/san/$(1).o: native/kernel.c native/lanes.h native/engine.h Makefile | build/san
	$$(CC) $$(CFLAGS) $$(STRICT) $$(SAN) -DWIDTH=$(2) $(3) -c $$< -o $$@
endef
$(eval $(call kernel,scalar,1,))
$(eval $(call kernel,avx2,8,-mavx2))
$(eval $(call kernel,avx512,16,-mavx512f))

build/opt/verify: $(addprefix build/opt/,$(OBJECTS))
	$(CC) $(OPT) $^ -o $@
build/san/verify: $(addprefix build/san/,$(OBJECTS))
	$(CC) $(SAN) $^ -o $@

native-check: build/opt/verify build/corpus.bin
	./build/opt/verify

sanitize: build/san/verify build/corpus.bin
	./build/san/verify

mutations: build/opt/verify build/san/verify build/corpus.bin
	$(PY) tests/mutations.py
	$(PY) tests/invalid.py
	$(PY) tests/native.py "$(CC)" "$(CFLAGS) $(STRICT)" "$(OPT)" "$(SAN)"

bench: build/opt/verify build/corpus.bin
	./build/opt/verify build/corpus.bin --bench

clean:
	rm -rf build
