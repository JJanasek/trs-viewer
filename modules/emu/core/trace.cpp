#include "trace.h"

namespace emu {

void Trace::window()
{
    size_t first = rows.size(), last = 0;
    for (size_t i = 0; i < rows.size(); ++i)
        if (rows[i].trigger) {
            if (first == rows.size())
                first = i;
            last = i;
        }
    if (first == rows.size())
        return;
    const size_t stop = last + 1;
    std::vector<TraceRow>(rows.begin() + static_cast<std::ptrdiff_t>(first),
                          rows.begin() + static_cast<std::ptrdiff_t>(stop)).swap(rows);
    auto cut = [&](auto& table) {
        size_t k = 0;
        for (auto& e : table)
            if (e.row >= first && e.row < stop) {
                e.row -= static_cast<uint32_t>(first);
                table[k++] = e;
            }
        table.resize(k);
        table.shrink_to_fit();
    };
    cut(beats);
    cut(rw);
}

} // namespace emu
