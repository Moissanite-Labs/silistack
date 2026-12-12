export OMP_NUM_THREADS := 1
PYTHON ?= python3
STRICT := -std=c11 -Wall -Wextra -Werror -Wpedantic
RELEASE := -O3 -fno-tree-vectorize
SANITIZE := -O1 -g -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer -no-pie
SOURCES := $(wildcard native/*.c)
INCLUDES := native/engine.h native/wide.inc

.PHONY: check generate clean bench python-check
check: python-check build/engine build/sanitized
	build/engine check build/cases.txt
	ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1 build/sanitized check build/cases.txt
	build/engine bench build/cases.txt

python-check: | build
	sha256sum --check SHA256SUMS
	$(PYTHON) -I -B verify.py check --export build/cases.txt
	$(PYTHON) -I -O -B verify.py check
	$(PYTHON) -I -B -W error verify.py check

bench: build/engine
	$(PYTHON) -I -B verify.py check --export build/cases.txt
	build/engine bench build/cases.txt

build/engine: $(SOURCES) $(INCLUDES) Makefile | build
	$(CC) $(STRICT) $(RELEASE) $(SOURCES) -o $@

build/sanitized: $(SOURCES) $(INCLUDES) Makefile | build
	$(CC) $(STRICT) $(SANITIZE) $(SOURCES) -o $@

build:
	mkdir -p build

generate:
	$(PYTHON) -I -B -W error verify.py generate

clean:
	rm -rf build
