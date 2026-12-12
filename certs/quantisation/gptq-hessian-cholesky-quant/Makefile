export OMP_NUM_THREADS := 1
export LC_ALL := C

PYTHON ?= python3
STRICT := -std=c11 -Wall -Wextra -Werror -Wpedantic -fno-tree-vectorize -ffp-contract=off
SAN := -O1 -g -fdebug-prefix-map="$(CURDIR)"=. -fsanitize=address,undefined \
       -fno-omit-frame-pointer -fno-sanitize-recover=all -no-pie
NATIVE := native/engine.c $(wildcard native/*.h)
DATA := data/obstructions.jsonl data/systems.jsonl

.PHONY: check python-check native-check bench sanitize regen clean
.NOTPARALLEL:
.DELETE_ON_ERROR:

check: python-check sanitize bench

build:
	mkdir -p $@

python-check: | build
	sha256sum $(DATA) | cmp - SHA256SUMS
	@set -eu; for flags in '-I -B' '-I -O -B' '-I -B -W error'; do \
		echo "$(PYTHON) $$flags"; \
		$(PYTHON) $$flags generate.py > build/systems.jsonl; \
		$(PYTHON) $$flags generate_obstructions.py > build/obstructions.jsonl; \
		for file in $(DATA); do cmp "$$file" "build/$${file##*/}"; done; \
		$(PYTHON) $$flags verify.py; \
		$(PYTHON) $$flags verify_obstructions.py; \
	done

regen: | build
	$(PYTHON) -I -B -W error generate.py > build/systems.jsonl
	$(PYTHON) -I -B -W error generate_obstructions.py > build/obstructions.jsonl
	mv build/systems.jsonl build/obstructions.jsonl data/
	sha256sum $(DATA) > SHA256SUMS

build/engine: $(NATIVE) Makefile | build
	$(CC) $(STRICT) -O3 native/engine.c -lm -o $@

build/sanitized: $(NATIVE) Makefile | build
	$(CC) $(STRICT) $(SAN) native/engine.c -lm -o $@

native-check: build/engine
	./build/engine

bench: build/engine
	./build/engine --bench

sanitize: build/sanitized
	ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1 ./build/sanitized

clean:
	rm -rf build
