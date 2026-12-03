/* QEMU machine mps2-an505 (Arm MPS2+ with the AN505 Cortex-M33 image). The core boots in the
   Secure state (like the Arduino-Pico firmware on the RP2350, PICO_PLATFORM=rp2350-arm-s), so
   everything lives at the Secure aliases: code in SSRAM1, data in SSRAM2. */
MEMORY
{
  FLASH (rx)  : ORIGIN = 0x10000000, LENGTH = 4M
  RAM   (rwx) : ORIGIN = 0x38000000, LENGTH = 2M
}
ENTRY(Reset_Handler)
__stack_size = 16K;
__heap_size = 4K;
SECTIONS
{
  .text : {
    KEEP(*(.vectors))
    *(.text*)
    KEEP(*(.init)) KEEP(*(.fini))
    *(.rodata*)
    . = ALIGN(4);
  } > FLASH
  .ARM.extab : { *(.ARM.extab* .gnu.linkonce.armextab.*) } > FLASH
  .ARM.exidx : { __exidx_start = .; *(.ARM.exidx* .gnu.linkonce.armexidx.*) __exidx_end = .; } > FLASH
  .init_array : {
    . = ALIGN(4);
    __preinit_array_start = .; KEEP(*(.preinit_array*)) __preinit_array_end = .;
    __init_array_start = .; KEEP(*(SORT(.init_array.*))) KEEP(*(.init_array*)) __init_array_end = .;
    __fini_array_start = .; KEEP(*(SORT(.fini_array.*))) KEEP(*(.fini_array*)) __fini_array_end = .;
    . = ALIGN(4);
  } > FLASH
  __data_load = LOADADDR(.data);
  .data : { . = ALIGN(8); __data_start = .; *(.data*) . = ALIGN(8); __data_end = .; } > RAM AT > FLASH
  .bss (NOLOAD) : { . = ALIGN(8); __bss_start = .; *(.bss*) *(COMMON) . = ALIGN(8); __bss_end = .; } > RAM
  /* heap and stack are reserved separately and not counted as static RAM (same as PlatformIO's report) */
  .heap (NOLOAD) : { . = ALIGN(8); end = .; __heap_start = .; . += __heap_size; __heap_end = .; } > RAM
  .stack (NOLOAD) : { . = ALIGN(8); __stack_limit = .; . += __stack_size; __stack_top = .; } > RAM
}
