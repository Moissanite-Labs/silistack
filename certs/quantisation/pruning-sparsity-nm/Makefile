CC ?= cc
PYTHON ?= python3
export OMP_NUM_THREADS := 1
export PYTHONDONTWRITEBYTECODE := 1
STRICT := -std=c11 -O3 -Wall -Wextra -Werror
SAN := -O1 -g -fno-omit-frame-pointer -fsanitize=address,undefined -fno-sanitize-recover=all
KERNEL := csrc/nm24.c csrc/nm24.h
OBS := csrc/obs_check.c csrc/obs_check.h
RUN := $(PYTHON) -I -B

.PHONY: all check test native parity verify sanitize bench adversarial regenerate sums integrity clean
all: build/libnm24.so build/nm24_test build/obs_test

build:
	mkdir -p $@

build/libnm24.so: $(KERNEL) $(OBS) | build
	$(CC) $(CPPFLAGS) $(CFLAGS) $(STRICT) -fPIC -shared $(filter %.c,$^) -o $@

build/nm24_test: $(KERNEL) csrc/nm24_test.c | build
	$(CC) $(CPPFLAGS) $(CFLAGS) $(STRICT) $(filter %.c,$^) -o $@

build/obs_test: $(OBS) csrc/obs_test.c | build
	$(CC) $(CPPFLAGS) $(CFLAGS) $(STRICT) $(filter %.c,$^) -o $@

build/portable: $(KERNEL) csrc/nm24_test.c | build
	$(CC) $(CPPFLAGS) $(CFLAGS) $(STRICT) -DNM24_PORTABLE $(filter %.c,$^) -o $@

build/san-nm24: $(KERNEL) csrc/nm24_test.c | build
	$(CC) $(CPPFLAGS) $(CFLAGS) $(STRICT) $(SAN) $(filter %.c,$^) -o $@

build/san-obs: $(OBS) csrc/obs_test.c | build
	$(CC) $(CPPFLAGS) $(CFLAGS) $(STRICT) $(SAN) $(filter %.c,$^) -o $@

native: all build/portable
	./build/nm24_test
	./build/portable
	./build/obs_test

sanitize: build/san-nm24 build/san-obs
	./build/san-nm24
	./build/san-obs

bench: build/nm24_test
	./build/nm24_test --bench

verify:
	$(RUN) src/verify.py

regenerate:
	$(RUN) src/corpus.py

adversarial:
	$(RUN) tests/mutate.py
	$(RUN) tests/corrupt.py

parity: all
	@set -e; for options in '-I -B' '-I -O -B' '-I -B -W error'; do \
		echo "$(PYTHON) $$options"; \
		$(PYTHON) $$options src/verify.py; \
		$(PYTHON) $$options -m unittest discover -s tests; \
		$(PYTHON) $$options tests/mutate.py; \
		$(PYTHON) $$options tests/corrupt.py; \
	done

sums:
	git ls-files -z -- . ':!SHA256SUMS' | LC_ALL=C sort -z | xargs -0 sha256sum > SHA256SUMS

integrity:
	sha256sum --strict -c SHA256SUMS
	@if git rev-parse --is-inside-work-tree >/dev/null 2>&1; then \
		test "$$(git ls-files -- . ':!SHA256SUMS' | LC_ALL=C sort)" = "$$(cut -c67- SHA256SUMS)"; \
	fi

test: native parity

check: integrity test sanitize

clean:
	rm -rf build
