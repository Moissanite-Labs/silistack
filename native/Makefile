BUILD = ../build
BASE = -std=c11 -Wall -Wextra -Wpedantic -Wconversion -Wshadow -Werror -fno-tree-vectorize
FAST = $(BASE) -O3 -fPIC
SAN = $(BASE) -O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all -fno-pie
KERNELS = domain scalar avx2 avx512
RELEASE = $(addprefix $(BUILD)/,$(addsuffix .o,$(KERNELS)))
CHECKED = $(addprefix $(BUILD)/san-,$(addsuffix .o,$(KERNELS)))

.PHONY: check bridge verify sanitise benchmark mutants
check: verify sanitise mutants benchmark
bridge: $(BUILD)/librollout.so

$(BUILD):
	mkdir -p $@

$(BUILD)/avx2.o $(BUILD)/san-avx2.o: ISA = -mavx2
$(BUILD)/avx512.o $(BUILD)/san-avx512.o: ISA = -mavx512f
$(BUILD)/%.o: %.c rollout.h Makefile | $(BUILD)
	$(CC) $(FAST) $(ISA) -c $< -o $@
$(BUILD)/san-%.o: %.c rollout.h Makefile | $(BUILD)
	$(CC) $(SAN) $(ISA) -c $< -o $@

$(BUILD)/librollout.so: $(RELEASE)
	$(CC) -shared $^ -o $@

$(BUILD)/run: $(RELEASE) $(BUILD)/driver.o
	$(CC) $^ -o $@

$(BUILD)/san-run: $(CHECKED) $(BUILD)/san-driver.o
	$(CC) $(SAN) -no-pie $^ -o $@

verify: $(BUILD)/run
	$< verify

sanitise: $(BUILD)/san-run
	$< verify

mutants: verify
	python3 -I -B -W error mutate.py "$(CC)" $(FAST)

benchmark: $(BUILD)/run
	OMP_NUM_THREADS=1 $< benchmark
