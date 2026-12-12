export OMP_NUM_THREADS := 1
PYTHON := python3
DATA := data/cache.json data/metadata.json data/blocks.sha256

.NOTPARALLEL:
.PHONY: check python-check mutations native-check bench regenerate clean
check: python-check mutations native-check

build:
	mkdir -p $@

python-check: | build
	sha256sum -c SHA256SUMS
	sha256sum $(DATA) > build/SHA256SUMS
	cmp SHA256SUMS build/SHA256SUMS
	@set -eu; for flags in '-I -B' '-I -O -B' '-I -B -W error'; do \
	    echo "$(PYTHON) $$flags"; \
	    $(PYTHON) $$flags generate.py build/cache.json; \
	    cmp build/cache.json data/cache.json; \
	    $(PYTHON) $$flags verify.py build/cache.json; \
	    $(PYTHON) $$flags metadata.py build/metadata.json; \
	    cmp build/metadata.json data/metadata.json; \
	    $(PYTHON) $$flags verify_metadata.py build/metadata.json; \
	    $(PYTHON) $$flags blocks.py build/blocks.bin; \
	    sha256sum build/blocks.bin > build/blocks.sha256; \
	    cmp build/blocks.sha256 data/blocks.sha256; \
	    $(PYTHON) $$flags verify_blocks.py build/blocks.bin; \
	done

build/blocks.bin: blocks.py | build
	$(PYTHON) -I -B -W error blocks.py $@

mutations: build/blocks.bin
	$(PYTHON) -I -B -W error tests/mutations.py

native-check bench: build/blocks.bin
	sha256sum -c data/blocks.sha256
	$(MAKE) -C native $(if $(filter bench,$@),bench,check)

regenerate: | build
	$(PYTHON) -I -B -W error generate.py data/cache.json
	$(PYTHON) -I -B -W error metadata.py data/metadata.json
	$(PYTHON) -I -B -W error blocks.py
	sha256sum build/blocks.bin > data/blocks.sha256
	sha256sum $(DATA) > SHA256SUMS

clean:
	rm -rf build
