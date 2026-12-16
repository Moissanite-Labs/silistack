CC ?= cc
PYTHON ?= python3
CFLAGS ?= -O3
STRICT = -std=c11 -Wall -Wextra -Werror
SOURCES = csrc/kv.c csrc/mla.c csrc/spectrum.c csrc/quant.c csrc/drift.c csrc/packed.c
HEADERS = csrc/kv.h csrc/rat.h
PY = $(PYTHON) -I -B
export OMP_NUM_THREADS := 1
export WEIGHTS := 0
.NOTPARALLEL:
.PHONY: all verify test check parity native sanitize bench regenerate sums manifest clean
all: build/libkv.so

build:
	mkdir -p $@

build/libkv.so: $(SOURCES) $(HEADERS) | build
	$(CC) $(CPPFLAGS) $(CFLAGS) $(STRICT) -fPIC -shared $(SOURCES) -o $@

build/kernel: tests/kernel.c csrc/kv.c csrc/kv.h | build
	$(CC) $(CPPFLAGS) $(CFLAGS) $(STRICT) tests/kernel.c csrc/kv.c -o $@

build/portable: tests/kernel.c csrc/kv.c csrc/kv.h | build
	$(CC) $(CPPFLAGS) $(CFLAGS) $(STRICT) -DKV_SCALAR_ONLY tests/kernel.c csrc/kv.c -o $@

native: build/kernel build/portable
	./build/kernel
	./build/portable

verify: all
	$(PY) certify.py

test: native verify
	$(PY) tests/run.py
	$(PY) tests/adversarial.py

parity: all
	@set -e; for mode in "" "-O" "-W error"; do \
	    echo "Checking $(PY) $$mode"; \
	    for script in src/*.py certify.py tests/run.py tests/adversarial.py bench.py; do \
	        $(PY) $$mode $$script; \
	    done; \
	    $(PY) $$mode certify.py --generate | cmp data/certificates.jsonl -; \
	done

check: sums native parity

sanitize: | build
	$(CC) -O1 -g $(STRICT) -fsanitize=address,undefined -fno-sanitize-recover=all \
	    -fno-omit-frame-pointer tests/kernel.c csrc/kv.c -o build/sanitized
	./build/sanitized

bench: all
	@$(PY) bench.py --run

regenerate: | build
	$(PY) certify.py --generate > build/certificates.jsonl
	mv build/certificates.jsonl data/certificates.jsonl

sums:
	sha256sum -c SHA256SUMS

manifest:
	git ls-files -z -- ':!SHA256SUMS' | LC_ALL=C sort -z | xargs -0 sha256sum > SHA256SUMS

clean:
	rm -rf build
