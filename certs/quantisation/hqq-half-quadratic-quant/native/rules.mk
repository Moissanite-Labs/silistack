NATIVE_DIR ?= native
BUILD_DIR ?= build
HQQ_FLAGS := -std=c11 -pedantic-errors -Wall -Wextra -Werror -Wconversion -Wshadow -fno-lto -fPIC
HQQ_SAN := -O1 -g -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer
HQQ_KERNELS := scalar.o avx2.o avx512f.o
HQQ_OBJECTS := $(HQQ_KERNELS) verify.o

.PHONY: native-check benchmark
native-check: $(BUILD_DIR)/verify $(BUILD_DIR)/san/verify $(BUILD_DIR)/libhqq.so
	$(BUILD_DIR)/verify
	$(BUILD_DIR)/san/verify

benchmark: $(BUILD_DIR)/verify
	OMP_NUM_THREADS=1 $(BUILD_DIR)/verify --benchmark

$(BUILD_DIR) $(BUILD_DIR)/san:
	mkdir -p $@

$(BUILD_DIR)/scalar.o $(BUILD_DIR)/san/scalar.o: ISA := -fno-tree-vectorize
$(BUILD_DIR)/avx2.o $(BUILD_DIR)/san/avx2.o: ISA := -mavx2
$(BUILD_DIR)/avx512f.o $(BUILD_DIR)/san/avx512f.o: ISA := -mavx512f

$(BUILD_DIR)/%.o: $(NATIVE_DIR)/%.c $(NATIVE_DIR)/hqq.h $(NATIVE_DIR)/rules.mk | $(BUILD_DIR)
	$(CC) $(HQQ_FLAGS) -O3 $(ISA) -c $< -o $@

$(BUILD_DIR)/san/%.o: $(NATIVE_DIR)/%.c $(NATIVE_DIR)/hqq.h $(NATIVE_DIR)/rules.mk | $(BUILD_DIR)/san
	$(CC) $(HQQ_FLAGS) $(HQQ_SAN) $(ISA) -c $< -o $@

$(BUILD_DIR)/libhqq.so: $(addprefix $(BUILD_DIR)/,$(HQQ_KERNELS))
	$(CC) -shared $^ -o $@

$(BUILD_DIR)/verify: $(addprefix $(BUILD_DIR)/,$(HQQ_OBJECTS))
	$(CC) $^ -o $@

$(BUILD_DIR)/san/verify: $(addprefix $(BUILD_DIR)/san/,$(HQQ_OBJECTS))
	$(CC) $(HQQ_SAN) -no-pie $^ -o $@
