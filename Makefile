.DELETE_ON_ERROR:
override export OMP_NUM_THREADS := 1
export ASAN_OPTIONS := detect_leaks=1:halt_on_error=1
export UBSAN_OPTIONS := halt_on_error=1:print_stacktrace=1
PYTHON := python3 -I -B -W error
STRICT := -std=c11 -Wall -Wextra -Werror -Wpedantic -Inative
opt := -O3
san := -O1 -g -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer -fno-pie
san_link := -no-pie
avx2 := -mavx2
avx512 := -mavx512f -DWIDE
units := check codes cuts scalar avx2 avx512
objects = $(addprefix build/$(1)/,$(addsuffix .o,$(units)))

.PHONY: all check regen reproduce native bench mutations clean variant
all: build/opt/verify build/batch.bin

build/batch.bin: batch.py certs/batch.json
	@mkdir -p build
	$(PYTHON) batch.py --emit $@

define configuration
build/$(1)/verify: $(call objects,$(1))
	$(CC) $($(1)) $($(1)_link) $$^ -lm -o $$@

build/$(1)/%.o: native/%.c native/engine.h Makefile
	@mkdir -p $$(@D)
	$(CC) $(STRICT) $($(1)) -c $$< -o $$@

build/$(1)/avx2.o build/$(1)/avx512.o: native/simd.c native/lanes.h native/engine.h Makefile
	@mkdir -p $$(@D)
	$(CC) $(STRICT) $($(1)) $$($$(basename $$(@F))) -c $$< -o $$@

# Replace exactly one object, leaving the other kernels as controls.
variant: variant-$(1)
.PHONY: variant-$(1)
variant-$(1):
	$(CC) $(STRICT) $($(1)) $($(1)_link) $$($$(UNIT)) "$$(WORK)/mutant.c" $$(filter-out build/$(1)/$$(UNIT).o,$(call objects,$(1))) -lm -o "$$(WORK)/$(1)"
endef

$(foreach config,opt san,$(eval $(call configuration,$(config))))

regen:
	$(PYTHON) tests/reproduce.py --write

reproduce:
	$(PYTHON) tests/reproduce.py

native: build/opt/verify build/san/verify build/batch.bin
	build/opt/verify
	build/san/verify

bench: build/opt/verify build/batch.bin
	build/opt/verify --bench

mutations: build/opt/verify build/san/verify build/batch.bin
	$(PYTHON) tests/mutate.py

check: reproduce native mutations
	$(MAKE) --no-print-directory bench

clean:
	rm -rf build
