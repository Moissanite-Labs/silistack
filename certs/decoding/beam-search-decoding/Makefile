export OMP_NUM_THREADS := 1
PYTHON ?= python3
STRICT := -std=c11 -Wall -Wextra -Werror -Wpedantic
OPT := $(STRICT) -O3 -fno-tree-vectorize
SAN := $(STRICT) -O1 -g -fno-omit-frame-pointer -fno-sanitize-recover=all \
       -fsanitize=address,undefined -no-pie
HEADERS := native/engine.h native/cases.h
CHECK_OBJS := build/cases.o build/verify.o
MUTANTS := $(addprefix build/fault_,masked penalty keep lengths scores indices)
SETS := beam native sampling

.NOTPARALLEL:
.DELETE_ON_ERROR:
.PHONY: check integrity native sanitize mutations python bench regenerate clean

check: integrity native sanitize mutations python bench

integrity:
	test "$(sort $(wildcard data/*.jsonl))" = "$(addprefix data/,$(addsuffix .jsonl,$(SETS)))"
	sha256sum -c SHA256SUMS

build:
	mkdir -p $@

build/%.o: native/%.c $(HEADERS) | build
	$(CC) $(OPT) -c $< -o $@

build/verify: build/engine.o $(CHECK_OBJS)
	$(CC) $^ -o $@

build/sanitized: native/engine.c native/cases.c native/verify.c $(HEADERS) | build
	$(CC) $(SAN) $(filter %.c,$^) -o $@

build/bench: build/engine.o build/bench.o
	$(CC) $^ -o $@

build/fault_%: test_faults.py native/engine.c $(HEADERS) $(CHECK_OBJS) | build
	$(PYTHON) -I -B -W error test_faults.py --emit $* > $@.c
	$(CC) $(STRICT) -O1 -Inative $@.c $(CHECK_OBJS) -o $@

native: build/verify
	./build/verify

sanitize: build/sanitized
	ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1 ./build/sanitized

mutations: $(MUTANTS)

python: mutations build/sanitized | build
	@set -eu; for flags in '-I -B' '-I -O -B' '-I -B -W error'; do \
	    echo "$(PYTHON) $$flags"; \
	    for name in $(SETS); do \
	        $(PYTHON) $$flags generate_$$name.py build/$$name.jsonl; \
	        cmp data/$$name.jsonl build/$$name.jsonl; \
	    done; \
	    $(PYTHON) $$flags verify_beam.py; \
	    $(PYTHON) $$flags verify_sampling.py; \
	    $(PYTHON) $$flags test_faults.py; \
	done

bench: build/bench
	./build/bench

regenerate:
	@set -eu; for name in $(SETS); do $(PYTHON) -I -B -W error generate_$$name.py; done
	sha256sum data/*.jsonl > SHA256SUMS

clean:
	$(RM) build/verify build/sanitized build/bench $(CHECK_OBJS) build/bench.o build/engine.o \
	    $(MUTANTS) $(addsuffix .c,$(MUTANTS)) $(addprefix build/,$(addsuffix .jsonl,$(SETS)))
	@if test -d build; then rmdir build; fi
