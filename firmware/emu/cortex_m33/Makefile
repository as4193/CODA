# CODA firmware for an emulated Cortex-M33 (QEMU mps2-an505). Usage: make -C firmware/emu/cortex_m33 -j6
# Compiler and CPU flags are the ones PlatformIO uses for the Pico 2 (RP2350) build of firmware/rp2350:
#   arm-none-eabi-gcc 16.1.0 (Arduino-Pico toolchain), -mcpu=cortex-m33 -march=armv8-m.main+fp+dsp
#   -mfloat-abi=softfp -mcmse -O2 -ffp-contract=off, CMSIS_NN defined -> CMSIS-NN DSP kernels (no MVE).
TC ?= $(HOME)/.platformio/packages/toolchain-rp2040-earlephilhower/bin/arm-none-eabi-
CC := $(TC)gcc
CXX := $(TC)g++
SIZE := $(TC)size
TFLM := ../../lib/tflm
COMMON := ../../common
BUILD := build
BOARD ?= qemu-cortex-m33

CPU := -mcpu=cortex-m33 -mthumb -march=armv8-m.main+fp+dsp -mfloat-abi=softfp -mcmse
INC := -I$(COMMON) -I$(TFLM) -I$(TFLM)/third_party/flatbuffers/include \
       -I$(TFLM)/third_party/gemmlowp -I$(TFLM)/third_party/ruy \
       -I$(TFLM)/third_party/cmsis_nn -I$(TFLM)/third_party/cmsis_nn/Include
DEFS := -DTF_LITE_STATIC_MEMORY -DTF_LITE_DISABLE_X86_NEON -DTF_LITE_STRIP_ERROR_STRINGS -DNDEBUG \
        -DCMSIS_NN -DCODA_TFLM_TIME -DCODA_BOARD_NAME=\"$(BOARD)\" \
        -DCODA_ARENA_BYTES=65536 -DCODA_MODEL_CAPACITY=131072 $(EXTRA_DEFS)
OPT := -O2 -ffp-contract=off -Werror=return-type -Wno-psabi -ffunction-sections -fdata-sections
CXXFLAGS := -std=gnu++17 -fno-exceptions -fno-rtti $(OPT) $(CPU) $(DEFS) $(INC) -w
CFLAGS := -std=gnu17 $(OPT) $(CPU) $(DEFS) $(INC) -w
# PlatformIO compiles the TFLM library with a forced <stdint.h> (lib/tflm-library.json)
LIBFLAGS := -include stdint.h

LIB_SRCS := $(shell find $(TFLM)/tensorflow $(TFLM)/third_party/cmsis_nn/Source -name '*.cc' -o -name '*.c' \
              | grep -v cortex_m_generic/micro_time.cc)
SRCS := $(LIB_SRCS) $(wildcard $(COMMON)/*.cc) $(wildcard $(COMMON)/*.c)
OBJS := $(patsubst %,$(BUILD)/%.o,$(subst ../../,,$(SRCS))) $(BUILD)/main.cc.o $(BUILD)/startup.c.o

coda_m33.elf: $(OBJS) an505.ld
	@echo link $@; $(CXX) $(CPU) -nostartfiles -T an505.ld -Wl,--gc-sections -Wl,-Map=$(BUILD)/coda_m33.map \
	  --specs=nosys.specs -o $@ $(OBJS) -lm 2>$(BUILD)/link.log || (cat $(BUILD)/link.log; false)
	@$(SIZE) $@

$(BUILD)/lib/%.cc.o: ../../lib/%.cc
	@mkdir -p $(dir $@); $(CXX) $(CXXFLAGS) $(LIBFLAGS) -c $< -o $@
$(BUILD)/lib/%.c.o: ../../lib/%.c
	@mkdir -p $(dir $@); $(CC) $(CFLAGS) $(LIBFLAGS) -c $< -o $@
$(BUILD)/common/%.cc.o: ../../common/%.cc
	@mkdir -p $(dir $@); $(CXX) $(CXXFLAGS) -c $< -o $@
$(BUILD)/common/%.c.o: ../../common/%.c
	@mkdir -p $(dir $@); $(CC) $(CFLAGS) -c $< -o $@
$(BUILD)/main.cc.o: main.cc
	@mkdir -p $(dir $@); $(CXX) $(CXXFLAGS) -c $< -o $@
$(BUILD)/startup.c.o: startup.c
	@mkdir -p $(dir $@); $(CC) $(CFLAGS) -c $< -o $@

clean:
	rm -rf $(BUILD) coda_m33.elf
