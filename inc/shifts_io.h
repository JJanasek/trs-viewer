#pragma once
// Alignment shift tables as CSV ("trace,offset" per line, # comments): what
// Align Traces' "Export Shifts…" writes and the GUI, Chain steps and trs-cli read.

#include <QString>

#include <cstdint>
#include <vector>

// Writes shifts for traces [first_trace, first_trace + shifts.size()),
// leaving out those marked kAlignDiscardShift.
bool saveShiftsCsv(const QString& path, int32_t first_trace,
                   const std::vector<int32_t>& shifts, QString& err_out);

// Reads a table written by saveShiftsCsv() (or by hand). Traces missing within
// the file's [min, max] trace range become kAlignDiscardShift.
bool loadShiftsCsv(const QString& path, int32_t& first_trace_out,
                   std::vector<int32_t>& shifts_out, QString& err_out,
                   int* bad_lines_out = nullptr);
