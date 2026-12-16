export OMP_NUM_THREADS := 1
export ASAN_OPTIONS := halt_on_error=1:detect_leaks=1
export UBSAN_OPTIONS := halt_on_error=1:print_stacktrace=1

PYTHON ?= python3
STRICT := -std=c11 -Wall -Wextra -Wpedantic -Werror -fno-tree-vectorize \
          -fno-fast-math -ffp-contract=off
SAN := -O1 -g -no-pie -fno-omit-frame-pointer -fsanitize=address,undefined \
       -fno-sanitize-recover=all -DNF4_MUTATE
SOURCES := native/kernels.c native/verify.c
CERT := data/certificates.json

.PHONY: check bench clean
check: build/nf4 build/nf4-san
	sha256sum -c SHA256SUMS
	sha256sum data/*.json | cmp - SHA256SUMS
	@set -eu; for flags in '-I -B' '-I -O -B' '-I -B -W error'; do \
		echo "$(PYTHON) $$flags"; \
		$(PYTHON) $$flags generate.py > build/certificates.json; \
		cmp build/certificates.json $(CERT); \
		$(PYTHON) $$flags verify.py; \
		$(PYTHON) $$flags mutations.py; \
		exe=build/nf4; \
		if test "$$flags" = '-I -B -W error'; then exe=build/nf4-san; fi; \
		$(PYTHON) $$flags crosscheck.py "$$exe"; \
	done
	./build/nf4
	./build/nf4-san
	./build/nf4 --bench

build:
	mkdir -p $@

build/nf4: $(SOURCES) native/nf4.h Makefile | build
	$(CC) $(STRICT) -O3 $(SOURCES) -o $@

build/nf4-san: $(SOURCES) native/nf4.h Makefile | build
	$(CC) $(STRICT) $(SAN) $(SOURCES) -o $@

bench: build/nf4
	./build/nf4 --bench

clean:
	$(RM) build/nf4 build/nf4-san build/certificates.json
	@if test -d build; then rmdir build; fi
