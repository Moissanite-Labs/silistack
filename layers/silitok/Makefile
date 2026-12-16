# SPDX-License-Identifier: Apache-2.0
# Builds strictly into /tmp/silitok_build/ so the repository stays 0-ELF, 0-weights, 0-__pycache__.

SHELL := /bin/bash
.SHELLFLAGS := -euo pipefail -c

CC       ?= gcc
CXX      ?= g++
PYTHON   ?= python3
BUILD_DIR := /tmp/silitok_build

CFLAGS   := -O3 -std=c11 -Wall -Wextra -Werror
CXXFLAGS := -O3 -std=c++20 -Wall -Wextra -Werror

.PHONY: all compile-c compile-cpp test-cpu test-3mode clean

all: test-cpu

$(BUILD_DIR):
	@mkdir -p /tmp/silitok_build

compile-c: $(BUILD_DIR)
	CUDA_VISIBLE_DEVICES="" $(CC) $(CFLAGS) -Iinclude tests/silitok_c_test.c -lm -o /tmp/silitok_build/silitok_c_test

compile-cpp: $(BUILD_DIR)
	CUDA_VISIBLE_DEVICES="" $(CXX) $(CXXFLAGS) -Iinclude tests/silitok_cpp_test.cpp -lm -o /tmp/silitok_build/silitok_cpp_test

test-cpu: compile-c compile-cpp
	CUDA_VISIBLE_DEVICES="" /tmp/silitok_build/silitok_c_test
	CUDA_VISIBLE_DEVICES="" /tmp/silitok_build/silitok_cpp_test
	CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 $(PYTHON) -I -B tests/test_silitok_cpu.py
	$(MAKE) clean

test-3mode: compile-c compile-cpp
	CUDA_VISIBLE_DEVICES="" /tmp/silitok_build/silitok_c_test
	CUDA_VISIBLE_DEVICES="" /tmp/silitok_build/silitok_cpp_test
	CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 $(PYTHON) -I -B tests/test_silitok_cpu.py > /tmp/silitok_build/out_b.json
	CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 $(PYTHON) -I -O -B tests/test_silitok_cpu.py > /tmp/silitok_build/out_ob.json
	CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 $(PYTHON) -I -B -W error tests/test_silitok_cpu.py > /tmp/silitok_build/out_werr.json
	cmp -s /tmp/silitok_build/out_b.json /tmp/silitok_build/out_ob.json
	cmp -s /tmp/silitok_build/out_b.json /tmp/silitok_build/out_werr.json
	cat /tmp/silitok_build/out_b.json
	$(MAKE) clean

clean:
	rm -f /tmp/silitok_build/silitok_c_test \
	      /tmp/silitok_build/silitok_cpp_test \
	      /tmp/silitok_build/out_b.json \
	      /tmp/silitok_build/out_ob.json \
	      /tmp/silitok_build/out_werr.json
	@rmdir /tmp/silitok_build 2>/dev/null || true
