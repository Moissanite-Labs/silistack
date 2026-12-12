export OMP_NUM_THREADS := 1
PYTHON ?= python3
STRICT := -std=c11 -Wall -Wextra -Werror -Wpedantic
OPT := -O3 -fno-tree-vectorize
SAN := -O1 -g -fno-omit-frame-pointer -fsanitize=address,undefined -fno-sanitize-recover=all -no-pie
SOURCES := native/verify.c native/kernels.h

.PHONY: check python-check native-check sanitize bench regenerate clean

check: python-check native-check sanitize

python-check:
	sha256sum -c SHA256SUMS
	@set -e; for flags in '-I -B' '-I -O -B' '-I -B -W error'; do \
		echo "$(PYTHON) $$flags"; \
		$(PYTHON) $$flags generate.py; \
		$(PYTHON) $$flags verify.py; \
		$(PYTHON) $$flags mutations.py; \
	done

build:
	mkdir -p $@

build/verify: $(SOURCES) Makefile | build
	$(CC) $(STRICT) $(OPT) native/verify.c -o $@

build/sanitize: $(SOURCES) Makefile | build
	$(CC) $(STRICT) $(SAN) native/verify.c -o $@

native-check: build/verify
	./build/verify
	./build/verify --dump > build/replay.jsonl
	$(PYTHON) -I -B replay.py < build/replay.jsonl
	$(PYTHON) -I -O -B replay.py < build/replay.jsonl
	$(PYTHON) -I -B -W error replay.py < build/replay.jsonl

sanitize: build/sanitize
	ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1 ./build/sanitize

bench: build/verify
	./build/verify --bench

regenerate:
	$(PYTHON) -I -B -W error generate.py --write

clean:
	rm -rf build
