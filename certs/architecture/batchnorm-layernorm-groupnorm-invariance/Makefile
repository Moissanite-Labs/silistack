override export OMP_NUM_THREADS := 1
PYTHON ?= python3
STRICT := -std=c11 -pedantic-errors -Wall -Wextra -Werror -Wshadow -Wconversion -Wstrict-prototypes -fno-tree-vectorize
RELEASE := -O3 -fPIC
SAN := -O1 -g -fno-omit-frame-pointer -fno-sanitize-recover=all -fsanitize=address,undefined -fno-pie
HEADERS := $(wildcard native/*.h)
NAMES := scalar avx2 avx512f
OBJECTS := $(addsuffix .o,$(NAMES) check tensor bench)
scalar := -mno-avx -DLANES=1
avx2 := -mavx2 -DLANES=8
avx512f := -mavx512f -DLANES=16

.PHONY: check python native sanitize mutations bench regenerate clean
.NOTPARALLEL:
check: python native sanitize mutations bench
	$(MAKE) --no-print-directory clean

python:
	@set -eu; for flags in '-I -B' '-I -O -B' '-I -B -W error'; do \
		echo "$(PYTHON) $$flags"; \
		$(PYTHON) $$flags generate.py --check; \
		$(PYTHON) $$flags verify.py; \
	done

regenerate:
	$(PYTHON) -I -B generate.py --write

native: .build/verify .build/kernels.so
	.build/verify
	$(PYTHON) -I -B -W error tests/bridge.py

sanitize: .build/san/verify
	ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1 $<

mutations: .build/verify
	$(PYTHON) -I -B -W error tests/mutate.py $(CC) $(STRICT) $(RELEASE)

bench: .build/verify
	$< --bench

.build .build/san:
	mkdir -p $@

.build/kernels.so: $(addprefix .build/,$(addsuffix .o,$(NAMES)))
	$(CC) -shared $^ -o $@

# Compile each path separately so the dispatcher stays on the baseline ISA.
define variant
$(1)/verify: $$(addprefix $(1)/,$$(OBJECTS))
	$$(CC) $(2) $(3) $$^ -o $$@

$$(addprefix $(1)/,$$(addsuffix .o,$$(NAMES))): $(1)/%.o: native/kernel.c $$(HEADERS) Makefile | $(1)
	$$(CC) $$(STRICT) $(2) $$($$*) -DIMPLEMENTATION=$$* -c $$< -o $$@

$(1)/%.o: native/%.c $$(HEADERS) Makefile | $(1)
	$$(CC) $$(STRICT) $(2) -c $$< -o $$@
endef
$(eval $(call variant,.build,$(RELEASE)))
$(eval $(call variant,.build/san,$(SAN),-no-pie))

clean:
	$(RM) -r .build
