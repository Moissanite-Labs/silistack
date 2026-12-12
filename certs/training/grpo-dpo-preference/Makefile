export OMP_NUM_THREADS := 1
PYTHON := python3
STRICT := -std=c11 -Wall -Wextra -Werror -Wpedantic
OPT := -O3 -fno-tree-vectorize
SAN := -O1 -g -fno-omit-frame-pointer -fsanitize=address,undefined -fno-sanitize-recover=all -no-pie
KERNEL := native/kernels.c native/kernels.h
BUILD := .build

.PHONY: check python bench regenerate clean
check: python $(BUILD)/verify $(BUILD)/sanitized $(BUILD)/bench
	$(BUILD)/verify $(BUILD)/fixtures
	$(PYTHON) -I -B -W error faults.py $(CC) $(STRICT) -O1
	ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1 $(BUILD)/sanitized $(BUILD)/fixtures
	$(BUILD)/bench

$(BUILD):
	mkdir -p $@

python: | $(BUILD)
	sha256sum -c data/SHA256SUMS
	$(PYTHON) -I -B -W error generate.py $(BUILD)/replay
	diff -ru data $(BUILD)/replay
	$(PYTHON) -I -B verify.py --export $(BUILD)/fixtures
	$(PYTHON) -I -O -B verify.py --export $(BUILD)/optimized
	$(PYTHON) -I -B -W error verify.py --export $(BUILD)/strict
	cmp $(BUILD)/fixtures $(BUILD)/optimized
	cmp $(BUILD)/fixtures $(BUILD)/strict

$(BUILD)/verify: native/verify.c $(KERNEL) | $(BUILD)
	$(CC) $(STRICT) $(OPT) $< native/kernels.c -o $@

$(BUILD)/sanitized: native/verify.c $(KERNEL) | $(BUILD)
	$(CC) $(STRICT) $(SAN) $< native/kernels.c -o $@

$(BUILD)/bench: native/bench.c $(KERNEL) | $(BUILD)
	$(CC) $(STRICT) $(OPT) $< native/kernels.c -o $@

bench: $(BUILD)/bench
	$<

regenerate:
	$(PYTHON) -I -B -W error generate.py data

clean:
	rm -rf -- .build
