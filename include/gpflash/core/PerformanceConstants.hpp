/**
 * PerformanceConstants.hpp -- the PERF_ constants: those of PerformanceConstantsDefault.hpp, or of a header of
 * your own that replaces it, for other hardware.
 *
 * GPFLASH_PERFORMANCE_CONSTANTS_HEADER names that header, quotes included; CMake's option of the same name sets it.
 * Every translation unit of a program must use the same one.
 */
#pragma once

#if defined(GPFLASH_PERFORMANCE_CONSTANTS_HEADER)
#include GPFLASH_PERFORMANCE_CONSTANTS_HEADER
#else
#include "gpflash/core/PerformanceConstantsDefault.hpp"
#endif
