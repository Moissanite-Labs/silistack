export OMP_NUM_THREADS := 1
export ASAN_OPTIONS := halt_on_error=1:detect_leaks=1
export UBSAN_OPTIONS := halt_on_error=1:print_stacktrace=1

PYTHON ?= python3
STRICT := -std=c11 -Wall -Wextra -Werror -Wpedantic
SOURCES := native/kernels.c native/verify.c
SANITIZE := -O1 -g -fno-omit-frame-pointer -no-pie \
            -fsanitize=address,undefined -fno-sanitize-recover=all

.PHONY: check bench clean
check: build/gemm build/gemm-san
	sha256sum -c SHA256SUMS
	sha256sum data/*.jsonl | cmp - SHA256SUMS
	@set -eu; for flags in '-I -B' '-I -O -B' '-I -B -W error'; do \
		echo "$(PYTHON) $$flags"; \
		$(PYTHON) $$flags generate.py > build/gemm.jsonl; \
		$(PYTHON) $$flags generate_limits.py > build/limits.jsonl; \
		cmp build/gemm.jsonl data/gemm.jsonl; \
		cmp build/limits.jsonl data/limits.jsonl; \
		$(PYTHON) $$flags bounds.py; \
		$(PYTHON) $$flags binary.py; \
		exe=build/gemm; \
		if test "$$flags" = '-I -B -W error'; then exe=build/gemm-san; fi; \
		echo "Checking $$exe"; \
		$(PYTHON) $$flags verify.py --native "$$exe"; \
	done
	./build/gemm --bench

build:
	mkdir -p $@

# Keep the scalar baseline scalar. Explicit vector intrinsics remain enabled.
build/gemm: $(SOURCES) native/gemm.h Makefile | build
	$(CC) $(STRICT) -O3 -fno-tree-vectorize $(SOURCES) -o $@

build/gemm-san: $(SOURCES) native/gemm.h Makefile | build
	$(CC) $(STRICT) $(SANITIZE) $(SOURCES) -o $@

bench: build/gemm
	./build/gemm --bench

clean:
	$(RM) build/gemm build/gemm-san build/gemm.jsonl build/limits.jsonl
	@if test -d build; then rmdir build; fi
