set(COMMON ${CMAKE_CURRENT_SOURCE_DIR}/../../../common)
idf_component_register(
  SRCS "main.cpp" "${COMMON}/coda_score.c"
  INCLUDE_DIRS "." "${COMMON}"
  PRIV_REQUIRES esp_driver_uart esp_hw_support esp_timer)
target_compile_options(${COMPONENT_LIB} PRIVATE -ffp-contract=off -O2)
