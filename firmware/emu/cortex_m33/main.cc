// CODA firmware for an emulated Cortex-M33 (QEMU machine mps2-an505), bare metal.
// Same firmware/common code, TFLM tree and CMSIS-NN (DSP) kernels as the Pico 2 (RP2350) build,
// compiled with the same compiler and CPU flags (see Makefile). Only this file differs: it talks
// to the MPS2 board's UART and timer instead of the Pico's USB serial and DWT cycle counter.
//
// "Cycles" here are EMULATED INSTRUCTION COUNTS: QEMU runs with `-icount shift=0`, so its
// virtual clock advances exactly 1 ns per executed instruction, and the 20 MHz board timer
// ticks once per 50 instructions. board_cycles() = timer ticks * 50. This is not real time.
#include <stdint.h>

#include "coda_board.h"
#include "coda_runtime.h"

namespace {
// CMSDK APB UART0 and CMSDK timer0, Secure aliases (Arm AN505 memory map).
struct Uart { volatile uint32_t data, state, ctrl, intstatus, bauddiv; };
struct Timer { volatile uint32_t ctrl, value, reload, intstatus; };
Uart* const UART0 = (Uart*)0x50200000u;
Timer* const TIMER0 = (Timer*)0x50000000u;
constexpr uint32_t kTimerHz = 20000000u;      // MPS2-AN505 SYSCLK in QEMU
constexpr uint32_t kInstrPerTick = 1000000000u / kTimerHz;  // with -icount shift=0: 50

uint32_t g_last = 0;
uint64_t g_ticks = 0;  // 64-bit tick count (the 32-bit down-counter wraps every 214 virtual seconds)
uint64_t ticks() {
  uint32_t now = 0xFFFFFFFFu - TIMER0->value;
  g_ticks += (uint32_t)(now - g_last);
  g_last = now;
  return g_ticks;
}
void put(const char* s) { while (*s) { while (UART0->state & 1u) {} UART0->data = (uint8_t)*s++; } }
}  // namespace

extern "C" {
int board_read(uint8_t* buf, int max) {
  int n = 0;
  while (n < max && (UART0->state & 2u)) buf[n++] = (uint8_t)UART0->data;  // RX buffer full
  return n;
}
void board_write(const uint8_t* buf, int n) {
  for (int i = 0; i < n; i++) {
    while (UART0->state & 1u) {}  // TX buffer full
    UART0->data = buf[i];
  }
}
uint32_t board_millis(void) { return (uint32_t)(ticks() / (kTimerHz / 1000u)); }
uint32_t board_cycles(void) { return (uint32_t)(ticks() * kInstrPerTick); }
// Reported so that host tools can turn counts into a nominal time: the Pico 2's 150 MHz.
// instructions / 150 MHz is a one-instruction-per-cycle ESTIMATE, not a measured latency.
uint32_t board_cpu_hz(void) { return 150000000u; }
const char* board_name(void) { return CODA_BOARD_NAME; }

void emu_fault(void) {
  put("\nCODA-EMU FAULT\n");
  for (;;) {}
}
}

int main() {
  UART0->bauddiv = 16;   // any legal divider: QEMU does not model the baud rate
  UART0->ctrl = 3;       // TX enable, RX enable (no interrupts: the firmware polls)
  TIMER0->reload = 0xFFFFFFFFu;
  TIMER0->value = 0xFFFFFFFFu;
  TIMER0->ctrl = 1;      // enable, free running
#ifdef CODA_EMU_CALIBRATE
  // Self-check of the instruction counter: this loop is exactly 3 instructions per iteration
  // (subs, cmp/bne folded as `subs; bne` + nop), so N iterations must read as ~3*N "cycles".
  {
    uint32_t c0 = board_cycles();
    __asm volatile("ldr r0, =1000000\n1: nop\n subs r0, #1\n bne 1b\n" ::: "r0", "cc");
    uint32_t d = board_cycles() - c0;
    char b[64] = "CAL 3000000 instructions measured as ";
    int n = 37;
    char t[12]; int k = 0;
    do { t[k++] = (char)('0' + d % 10); d /= 10; } while (d);
    while (k) b[n++] = t[--k];
    b[n++] = '\n'; b[n] = 0;
    put(b);
  }
#endif
  coda_setup();
  for (;;) coda_poll();
}
