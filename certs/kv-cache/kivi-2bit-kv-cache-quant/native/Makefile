BUILD := ../build
DATA := $(BUILD)/blocks.bin
BASE := -std=c11 -pedantic-errors -Wall -Wextra -Werror -Wshadow -Wstrict-prototypes -Wconversion
SAN := -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer -fno-pie
ISA_scalar := -fno-tree-vectorize
ISA_avx2 := -mavx2
ISA_avx512f := -mavx512f
UNITS := runner scalar avx2 avx512f
OBJECTS := $(UNITS:%=$(BUILD)/%.o)
SANITISED := $(UNITS:%=$(BUILD)/san-%.o)
export OMP_NUM_THREADS := 1

.PHONY: check verify bench mutate build-mutant
check: verify
	ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1 python3 -I -B -W error invalid.py
	python3 -I -B -W error mutate.py
	$(BUILD)/runner bench $(DATA)

verify: $(BUILD)/runner $(BUILD)/san-runner $(DATA)
	$(BUILD)/runner verify $(DATA)
	ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1 $(BUILD)/san-runner verify $(DATA)

bench: $(BUILD)/runner $(DATA)
	$(BUILD)/runner bench $(DATA)

mutate: $(BUILD)/runner $(DATA)
	python3 -I -B -W error mutate.py

$(BUILD):
	mkdir -p $@

$(BUILD)/%.o: %.c kernels.h simd.inc Makefile | $(BUILD)
	$(CC) $(BASE) -O3 $(ISA_$*) -c $< -o $@

$(BUILD)/san-%.o: %.c kernels.h simd.inc Makefile | $(BUILD)
	$(CC) $(BASE) -O1 -g $(SAN) $(ISA_$*) -c $< -o $@

$(BUILD)/runner: $(OBJECTS)
	$(CC) $^ -o $@

$(BUILD)/san-runner: $(SANITISED)
	$(CC) $(SAN) -no-pie $^ -o $@

# Replace only the selected translation unit. The verifier stays unchanged.
build-mutant:
	$(CC) $(BASE) -O3 $(ISA_$(UNIT)) -I. $(DEST)/mutant.c \
	  $(filter-out $(BUILD)/$(UNIT).o,$(OBJECTS)) -o $(DEST)/mutant
