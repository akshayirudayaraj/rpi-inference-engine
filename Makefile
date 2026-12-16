# Host build (macOS). The engine in src/ is freestanding C.
#
#   make                    build build/run (the host program)
#   make test               build and run each test/test_*.c
#   make ref                write the reference files to ref/
#   make check-freestanding make sure that the engine needs only platform.h
#   make clean

CC      ?= cc
PYTHON  ?= .venv/bin/python
BUILD   := build

WARN    := -Wall -Wextra -Werror
CFLAGS  := -std=gnu2x -O2 -g $(WARN) -Isrc -Iplatform
# Engine flags: no libc, no hosted headers, no compiler-added runtime calls.
# Do not add -ffast-math: it changes the results of float operations.
EFLAGS  := $(CFLAGS) -ffreestanding -fno-stack-protector

ENGINE_SRCS := $(wildcard src/*.c)
ENGINE_OBJS := $(patsubst src/%.c,$(BUILD)/src/%.o,$(ENGINE_SRCS))
HOST_OBJS   := $(BUILD)/platform/host.o
TEST_SRCS   := $(wildcard test/test_*.c)
TESTS       := $(patsubst test/%.c,$(BUILD)/test/%,$(TEST_SRCS))

.PHONY: all test ref check-freestanding clean
all: $(BUILD)/run

$(BUILD)/src/%.o: src/%.c $(wildcard src/*.h platform/*.h)
	@mkdir -p $(dir $@)
	$(CC) $(EFLAGS) -c $< -o $@

$(BUILD)/platform/%.o: platform/%.c $(wildcard platform/*.h)
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@

$(BUILD)/test/ref.o: test/ref.c test/ref.h
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@

# The host program: engine + host platform + host/main.c
$(BUILD)/run: host/main.c $(ENGINE_OBJS) $(HOST_OBJS)
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) $^ -lm -o $@

# One program for each test/test_*.c file
$(BUILD)/test/test_%: test/test_%.c $(BUILD)/test/ref.o $(ENGINE_OBJS) $(HOST_OBJS)
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -Itest $^ -lm -o $@

test: $(TESTS)
	@fail=0; for t in $(TESTS); do echo "== $$t"; ./$$t || fail=1; done; \
	if [ $$fail -eq 0 ]; then echo "ALL TESTS PASSED"; else echo "SOME TESTS FAILED"; exit 1; fi

ref:
	$(PYTHON) tools/dump_reference.py

# 1. The engine can include only the freestanding headers and its own headers.
# 2. After a partial link, the engine can need only plat_* and mem* symbols.
FREESTANDING_HDRS := stdint|stddef|stdbool|stdarg|limits|float|stdalign|stdnoreturn|arm_neon
ALLOWED_SYMS      := _plat_[a-z_0-9]*|_memcpy|_memset|_memmove|_memcmp
check-freestanding: $(ENGINE_OBJS)
	@bad=$$(grep -nE '#[[:space:]]*include[[:space:]]*<' src/*.c src/*.h 2>/dev/null \
	  | grep -vE '<($(FREESTANDING_HDRS))\.h>'); \
	if [ -n "$$bad" ]; then echo "hosted headers in the engine:"; echo "$$bad"; exit 1; fi
	@ld -r -o $(BUILD)/engine.o $(ENGINE_OBJS)
	@bad=$$(nm -u $(BUILD)/engine.o | awk '{print $$NF}' | grep -vxE '$(ALLOWED_SYMS)'); \
	if [ -n "$$bad" ]; then echo "symbols that the engine does not supply:"; echo "$$bad"; exit 1; fi
	@echo "engine is freestanding: it needs only plat_* and mem*"

clean:
	rm -rf $(BUILD)
