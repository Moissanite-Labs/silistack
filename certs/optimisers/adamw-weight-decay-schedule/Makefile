export OMP_NUM_THREADS := 1
export LC_ALL := C
PYTHON := python3
SUITES := core native period precision
SOURCES := $(wildcard native/*.c)
HEADERS := $(wildcard native/*.h)
STRICT := -std=c11 -Wall -Wextra -Werror -Wpedantic -fno-tree-vectorize
SAN := -O1 -g -fno-omit-frame-pointer -fno-pie -no-pie -fsanitize=address,undefined -fno-sanitize-recover=all

.NOTPARALLEL:
.PHONY: check verify native sanitize faults bench regen clean

check: verify native sanitize faults bench

verify:
	$(PYTHON) -I -B verify.py
	$(PYTHON) -I -O -B verify.py
	$(PYTHON) -I -B -W error verify.py

native: build/engine
	$< data/native.jsonl

sanitize: build/engine-san
	ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1 $< data/native.jsonl

faults: build/engine
	$(PYTHON) -I -B -W error proofs/faults.py

bench: build/engine
	$< --bench

build/engine: $(SOURCES) $(HEADERS) Makefile | build
	$(CC) $(STRICT) -O3 $(SOURCES) -o $@

build/engine-san: $(SOURCES) $(HEADERS) Makefile | build
	$(CC) $(STRICT) $(SAN) $(SOURCES) -o $@

build:
	mkdir -p $@

regen: | build
	set -e; for suite in $(SUITES); do \
	  $(PYTHON) -I -B -W error proofs/$${suite}_generate.py > build/$$suite.jsonl; \
	  $(PYTHON) -I -B -W error proofs/$${suite}_verify.py build/$$suite.jsonl; \
	done
	set -e; for suite in $(SUITES); do mv build/$$suite.jsonl data/; done
	sha256sum $(addprefix data/,$(addsuffix .jsonl,$(SUITES))) > SHA256SUMS

clean:
	$(RM) build/engine build/engine-san $(addprefix build/,$(addsuffix .jsonl,$(SUITES)))
