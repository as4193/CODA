// Minimal Cortex-M33 start-up for QEMU mps2-an505: vector table, .data/.bss, FPU, C++ constructors.
#include <stdint.h>
#include <sys/types.h>

extern uint32_t __data_load, __data_start, __data_end, __bss_start, __bss_end, __stack_top, __stack_limit;
extern char __heap_start, __heap_end;
void __libc_init_array(void);
int main(void);
void emu_fault(void);

void Reset_Handler(void) {
  __asm volatile("msr msplim, %0" : : "r"(&__stack_limit));  // stack overflow -> fault, not corruption
  *(volatile uint32_t*)0xE000ED88u |= (0xFu << 20);          // CPACR: enable the FPU (CP10, CP11)
  __asm volatile("dsb\n isb");
  for (uint32_t *s = &__data_load, *d = &__data_start; d < &__data_end;) *d++ = *s++;
  for (uint32_t* d = &__bss_start; d < &__bss_end;) *d++ = 0;
  __libc_init_array();
  main();
  for (;;) {}
}

static void Default_Handler(void) { emu_fault(); }

__attribute__((section(".vectors"), used)) static void (*const g_vectors[16])(void) = {
    (void (*)(void))(&__stack_top), Reset_Handler,
    Default_Handler, Default_Handler, Default_Handler, Default_Handler, Default_Handler, Default_Handler,
    0, 0, 0, Default_Handler, Default_Handler, 0, Default_Handler, Default_Handler,
};

// newlib hooks (nothing in the firmware prints or allocates on purpose; these keep the link honest)
void _init(void) {}
void _fini(void) {}
caddr_t _sbrk(int incr) {
  static char* brk = &__heap_start;
  if (brk + incr > &__heap_end) return (caddr_t)-1;
  char* p = brk;
  brk += incr;
  return (caddr_t)p;
}
// TFLM calls abort() on internal assertion failures: report it on the UART and stop
// (also keeps newlib's signal/malloc machinery out of the image).
void abort(void) { emu_fault(); for (;;) {} }
void _exit(int code) { (void)code; emu_fault(); for (;;) {} }
