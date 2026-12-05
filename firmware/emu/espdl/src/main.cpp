// CODA + ESP-DL on the ESP32-S3: the .espdl model exported by esp-ppq (src/coda/runtimes.py espdl())
// runs in Espressif's ESP-DL runtime and answers the CODA serial protocol (firmware/README.md), so the
// score that esp-ppq's simulator predicts can be compared with what the chip (or QEMU) computes.
//
// Differences from the TFLite Micro firmware (firmware/esp32):
//   - no built-in model: the host uploads the .espdl file (MODEL_BEGIN / MODEL_CHUNK / MODEL_END);
//   - ESP-DL tensors are int8 with a power-of-two scale 2^exponent and zero point 0; the input is
//     quantized as esp-ppq does for the ESP32-S3: q = clip(floor(x / 2^e + 0.5), -128, 127);
//   - two extra commands: 0x20 CAL (instruction-count self-check for emulators) and
//     0x21 RECON (the int8 output of the last inference, to compare with the simulator value by value).
// The score is the same reconstruction MSE, computed by the same firmware/common/coda_score.c.
#include <math.h>
#include <string.h>

#include "coda_board.h"
#include "coda_protocol.h"
#include "coda_score.h"
#include "dl_model_base.hpp"
#include "driver/uart.h"
#include "esp_cpu.h"
#include "esp_heap_caps.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "sdkconfig.h"

#define CODA_UART UART_NUM_0
#ifndef CODA_BAUD  // env esp32s3_115k builds with 115200 (fallback for the real board, docs/esp32s3_real.md)
#define CODA_BAUD 921600
#endif
#define MODEL_CAPACITY (128 * 1024)
#define CMD_CAL 0x20
#define CMD_RECON 0x21

extern "C" {
int board_read(uint8_t* buf, int max) {
  size_t avail = 0;
  uart_get_buffered_data_len(CODA_UART, &avail);
  if (avail == 0) return uart_read_bytes(CODA_UART, buf, 1, pdMS_TO_TICKS(5)) > 0 ? 1 : 0;
  if ((int)avail > max) avail = (size_t)max;
  int r = uart_read_bytes(CODA_UART, buf, avail, 0);
  return r > 0 ? r : 0;
}
void board_write(const uint8_t* buf, int n) {
  uart_write_bytes(CODA_UART, (const char*)buf, n);
  uart_wait_tx_done(CODA_UART, portMAX_DELAY);
}
uint32_t board_millis(void) { return (uint32_t)(esp_timer_get_time() / 1000); }
uint32_t board_cycles(void) { return (uint32_t)esp_cpu_get_cycle_count(); }
uint32_t board_cpu_hz(void) { return CONFIG_ESP_DEFAULT_CPU_FREQ_MHZ * 1000000u; }
const char* board_name(void) { return "esp32s3-espdl"; }
}

namespace {
uint8_t* g_model_buf = nullptr;  // uploaded .espdl file (16-byte aligned, internal RAM)
dl::Model* g_model = nullptr;
dl::TensorBase* g_in = nullptr;
dl::TensorBase* g_out = nullptr;
uint32_t g_model_len = 0, g_model_crc = 0, g_upload_len = 0, g_heap_before = 0, g_heap_used = 0;
float g_in_s = 0, g_out_s = 0, g_tau = 3.4e38f;
bool g_have_output = false;
alignas(4) uint8_t g_rx[8 + CODA_MAX_PAYLOAD];
alignas(4) uint8_t g_tx[128];

void put_u32(uint8_t* p, uint32_t v) { memcpy(p, &v, 4); }
void put_f32(uint8_t* p, float v) { memcpy(p, &v, 4); }
uint32_t get_u32(const uint8_t* p) { uint32_t v; memcpy(&v, p, 4); return v; }

void unload() {
  if (g_model) { delete g_model; g_model = nullptr; }
  g_in = g_out = nullptr;
  g_have_output = false;
}

uint8_t load_model(uint32_t len) {
  unload();
  g_model_len = len;
  g_model_crc = coda_crc32(0, g_model_buf, len);
  g_heap_before = (uint32_t)heap_caps_get_free_size(MALLOC_CAP_INTERNAL);
  g_model = new dl::Model((const char*)g_model_buf, fbs::MODEL_LOCATION_IN_FLASH_RODATA, 0,
                          dl::MEMORY_MANAGER_GREEDY, nullptr, true);
  g_heap_used = g_heap_before - (uint32_t)heap_caps_get_free_size(MALLOC_CAP_INTERNAL);
  auto& ins = g_model->get_inputs();
  auto& outs = g_model->get_outputs();
  if (ins.size() != 1 || outs.size() != 1) { unload(); return CODA_ERR_ALLOC; }
  g_in = ins.begin()->second;
  g_out = outs.begin()->second;
  if (g_in->dtype != dl::DATA_TYPE_INT8 || g_out->dtype != dl::DATA_TYPE_INT8 ||
      g_in->size != CODA_WIN_VALUES || g_out->size != CODA_WIN_VALUES) { unload(); return CODA_ERR_SHAPE; }
  g_in_s = ldexpf(1.0f, (int)g_in->exponent);    // scale = 2^exponent (exact)
  g_out_s = ldexpf(1.0f, (int)g_out->exponent);
  return CODA_OK;
}

void send(uint8_t cmd, uint8_t status, const uint8_t* payload, uint16_t len) {
  uint8_t hdr[6] = {0xDA, 0xC0, cmd, status, (uint8_t)(len & 0xFF), (uint8_t)(len >> 8)};
  uint32_t crc = coda_crc32(coda_crc32(0, hdr + 2, 4), payload, len);
  uint8_t tail[4];
  put_u32(tail, crc);
  board_write(hdr, 6);
  if (len) board_write(payload, len);
  board_write(tail, 4);
}

bool read_exact(uint8_t* buf, uint32_t n, uint32_t timeout_ms) {
  uint32_t got = 0, t0 = board_millis();
  while (got < n) {
    int r = board_read(buf + got, (int)(n - got));
    if (r > 0) { got += (uint32_t)r; t0 = board_millis(); }
    else if (board_millis() - t0 > timeout_ms) return false;
  }
  return true;
}

uint16_t info(uint8_t* p) {  // same 92-byte layout as firmware/common/coda_runtime.cc
  memset(p, 0, 92);
  p[0] = CODA_PROTO_VERSION;
  p[1] = 1;  // model source: uploaded
  uint16_t wl = CODA_WIN_LEN, nf = CODA_N_FEAT;
  memcpy(p + 2, &wl, 2);
  memcpy(p + 4, &nf, 2);
  put_u32(p + 8, board_cpu_hz());
  put_u32(p + 12, g_heap_before);               // "arena": free internal heap before the model was loaded
  put_u32(p + 16, g_model ? g_heap_used : 0);   // heap taken by ESP-DL for this model (parameters + tensors)
  put_u32(p + 20, g_model ? g_model_len : 0);
  put_u32(p + 24, g_model ? g_model_crc : 0);
  put_f32(p + 28, g_in_s);
  put_f32(p + 36, g_out_s);                     // zero points stay 0
  put_f32(p + 44, g_tau);
  put_u32(p + 48, MODEL_CAPACITY);
  strncpy((char*)p + 52, board_name(), 23);
  strncpy((char*)p + 76, "esp-dl-3.3.15", 15);
  return 92;
}

void handle(uint8_t cmd, uint8_t* pl, uint16_t len) {
  uint8_t* t = g_tx;
  switch (cmd) {
    case CODA_CMD_INFO:
      send(cmd, CODA_OK, t, info(t));
      return;
    case CODA_CMD_GET_TAU:
      put_f32(t, g_tau);
      send(cmd, CODA_OK, t, 4);
      return;
    case CODA_CMD_SET_TAU:
      if (len != 4) break;
      memcpy(&g_tau, pl, 4);
      put_f32(t, g_tau);
      send(cmd, CODA_OK, t, 4);
      return;
    case CODA_CMD_INFER_F32: {
      if (len != CODA_WIN_VALUES * 4) break;
      if (!g_model) { send(cmd, CODA_ERR_NO_MODEL, t, 0); return; }
      const float* x = (const float*)pl;
      int8_t* q = (int8_t*)g_in->data;
      const float inv = 1.0f / g_in_s;  // power of two: exact
      for (int i = 0; i < CODA_WIN_VALUES; i++) {
        float v = floorf(x[i] * inv + 0.5f);  // esp-ppq ROUND_HALF_UP
        if (v < -128.0f) v = -128.0f;
        if (v > 127.0f) v = 127.0f;
        q[i] = (int8_t)v;
      }
      uint32_t c0 = board_cycles();
      g_model->run();
      uint32_t c1 = board_cycles();
      float score = coda_mse(x, (const int8_t*)g_out->data, CODA_WIN_VALUES, g_out_s, 0);
      uint32_t c2 = board_cycles();
      g_have_output = true;
      put_f32(t, score);
      put_u32(t + 4, c1 - c0);
      put_u32(t + 8, c2 - c0);
      t[12] = score > g_tau ? 1 : 0;
      send(cmd, CODA_OK, t, 13);
      return;
    }
    case CMD_RECON:
      if (!g_have_output) { send(cmd, CODA_ERR_NO_MODEL, t, 0); return; }
      send(cmd, CODA_OK, (const uint8_t*)g_out->data, CODA_WIN_VALUES);
      return;
    case CMD_CAL: {  // u32 n -> u32 cycle-counter delta for a loop of exactly 2 instructions x n
      if (len != 4) break;
      uint32_t n = get_u32(pl);
      if (n == 0) break;
      uint32_t c0 = board_cycles();
      __asm__ volatile("1: addi %0, %0, -1\n bnez %0, 1b" : "+r"(n));
      uint32_t c1 = board_cycles();
      put_u32(t, c1 - c0);
      send(cmd, CODA_OK, t, 4);
      return;
    }
    case CODA_CMD_MODEL_BEGIN: {
      if (len != 4) break;
      uint32_t n = get_u32(pl);
      if (n > MODEL_CAPACITY) { send(cmd, CODA_ERR_TOO_BIG, t, 0); return; }
      unload();
      g_upload_len = n;
      send(cmd, CODA_OK, t, 0);
      return;
    }
    case CODA_CMD_MODEL_CHUNK: {
      if (len < 4) break;
      uint32_t off = get_u32(pl), n = len - 4u;
      if (off + n > g_upload_len) { send(cmd, CODA_ERR_TOO_BIG, t, 0); return; }
      memcpy(g_model_buf + off, pl + 4, n);
      send(cmd, CODA_OK, t, 0);
      return;
    }
    case CODA_CMD_MODEL_END: {
      if (len != 4) break;
      if (coda_crc32(0, g_model_buf, g_upload_len) != get_u32(pl)) { send(cmd, CODA_ERR_CRC, t, 0); return; }
      uint8_t st = load_model(g_upload_len);
      send(cmd, st, t, info(t));
      return;
    }
    default:
      send(cmd, CODA_ERR_CMD, t, 0);
      return;
  }
  send(cmd, CODA_ERR_LEN, t, 0);
}

void poll() {
  uint8_t b;
  if (board_read(&b, 1) != 1 || b != 0xC0) return;
  if (!read_exact(&b, 1, 200) || b != 0xDA) return;
  uint8_t hdr[3];
  if (!read_exact(hdr, 3, 200)) return;
  uint16_t len = (uint16_t)(hdr[1] | (hdr[2] << 8));
  if (len > CODA_MAX_PAYLOAD) { send(hdr[0], CODA_ERR_LEN, g_tx, 0); return; }
  if (!read_exact(g_rx, len + 4u, 1000)) return;
  uint32_t crc = coda_crc32(coda_crc32(0, hdr, 3), g_rx, len);
  if (crc != get_u32(g_rx + len)) { send(hdr[0], CODA_ERR_CRC, g_tx, 0); return; }
  handle(hdr[0], g_rx, len);
}
}  // namespace

extern "C" void app_main(void) {
  uart_config_t cfg = {};
  cfg.baud_rate = CODA_BAUD;
  cfg.data_bits = UART_DATA_8_BITS;
  cfg.parity = UART_PARITY_DISABLE;
  cfg.stop_bits = UART_STOP_BITS_1;
  cfg.flow_ctrl = UART_HW_FLOWCTRL_DISABLE;
  cfg.source_clk = UART_SCLK_DEFAULT;
  uart_driver_install(CODA_UART, 16384, 4096, 0, nullptr, 0);
  uart_param_config(CODA_UART, &cfg);
  // Real board: with CONFIG_ESP_CONSOLE_NONE nothing else routes UART0 to its pins (QEMU does not care).
  uart_set_pin(CODA_UART, 43, 44, UART_PIN_NO_CHANGE, UART_PIN_NO_CHANGE);  // U0TXD, U0RXD
  g_model_buf = (uint8_t*)heap_caps_aligned_alloc(16, MODEL_CAPACITY, MALLOC_CAP_INTERNAL);
  for (;;) poll();
}
