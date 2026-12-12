export OMP_NUM_THREADS := 1
export ASAN_OPTIONS := detect_leaks=1:halt_on_error=1
export UBSAN_OPTIONS := halt_on_error=1
PYTHON ?= python3
STRICT := -std=c11 -Wall -Wextra -Wpedantic -Werror -fno-tree-vectorize
SAN := -O1 -g -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer -no-pie
DEPS := native/kernels.c native/kernels.h Makefile

.NOTPARALLEL:
.PHONY: check python native sanitize mutations bench regenerate clean
check: python native sanitize mutations bench clean

python: build/bridge
	@set -eu; for flags in '-I -B' '-I -O -B' '-I -B -W error'; do \
		echo "$(PYTHON) $$flags"; \
		$(PYTHON) $$flags generate.py; \
		$(PYTHON) $$flags verify.py; \
		$(PYTHON) $$flags mutate.py; \
		$(PYTHON) $$flags cross.py build/bridge; \
	done
	sha256sum -c SHA256SUMS

native: build/check
	./build/check

sanitize: build/check-san build/bridge-san
	./build/check-san
	$(PYTHON) -I -B -W error cross.py build/bridge-san

mutations:
	$(PYTHON) -I -B -W error native/mutate.py $(CC) $(STRICT) -O3

bench: build/check
	./build/check --bench

regenerate:
	$(PYTHON) -I -B -W error generate.py --write
	$(PYTHON) -I -B -W error verify.py

build:
	mkdir -p $@

build/%-san: native/%.c $(DEPS) | build
	$(CC) $(STRICT) $(SAN) $< native/kernels.c -o $@

build/%: native/%.c $(DEPS) | build
	$(CC) $(STRICT) -O3 $< native/kernels.c -o $@

clean:
	$(RM) build/check build/bridge build/check-san build/bridge-san
	@if test -d build; then rmdir build; fi
