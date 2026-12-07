// sca-sim-trace's CortexMEmulator, natively: one Unicorn engine plus a
// capstone handle, the same hooks in the same order, the same per-row
// record and the same cycle models (emulator.py 643-1337).
//
// Hook semantics kept exactly:
//  * UC_HOOK_CODE, then UC_HOOK_MEM_WRITE, then UC_HOOK_MEM_READ (all
//    addresses), after UC_HOOK_MEM_UNMAPPED; TBs are flushed whenever hooks
//    are added or removed (the fast unrecorded path removes them).
//  * A row is closed ("finalised") at the next code hook, or at the return.
//  * The read hook reads the bus value itself (Unicorn reports 0).
//  * Hooks never throw: they record an error Status and stop the engine.
#pragma once

#include "boards.h"
#include "capstone_rt.h"
#include "cycle_model.h"
#include "elf_image.h"
#include "run_context.h"
#include "trace.h"

#include <unicorn/unicorn.h>

#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

namespace emu {

constexpr uint64_t kMaxInstructions = 2'000'000;         // emulator.MAX_INSTRUCTIONS
constexpr uint64_t kMaxInstructionsRecorded = 50'000'000; // api.emulate's recorded call

// Static facts about one instruction (CortexMEmulator._decode), cached by pc.
struct Decoded {
    std::string mnemonic;
    std::vector<int> src, dst;      // Unicorn ids, capstone order (pc/cpsr/apsr/itstate dropped)
    int n_list = 0;
    std::vector<int> muls;          // multiplicand registers (multiplies only)
    bool writes_pc = false;
    uint64_t opcode = 0;
    int n_op = 0;                   // op1..op3 come from src[:n_op]
    std::vector<int> addr_regs;     // registers the bus address is formed from (sorted, unique)
    std::vector<int> dst_apsr;      // dst + APSR: what a row reads back when it closes
    // the mnemonic's id in the trace being recorded (valid while mnem_gen
    // equals the emulator's trace generation)
    mutable uint64_t mnem_gen = 0;
    mutable uint16_t mnem_id = 0;
};

class Emulator {
public:
    // CortexMEmulator(fw, target=board). nullptr with err on failure
    // (unknown cpu, return_magic inside a segment, capstone missing, ...).
    static std::unique_ptr<Emulator> create(const ElfImage& img, const Board& board, std::string& err);
    ~Emulator();
    Emulator(const Emulator&) = delete;
    Emulator& operator=(const Emulator&) = delete;

    const Board& board() const { return tc_; }
    const ElfImage& image() const { return img_; }
    uc_engine* engine() const { return uc_; }

    // bump allocator from heap_base, 4-aligned; false with Python's
    // MemoryError text ("SRAM scratch exhausted") past heap_limit
    bool alloc(uint32_t size, const uint8_t* data, uint32_t& ptr, std::string& err);
    bool write(uint32_t addr, const void* data, size_t n);
    bool read(uint32_t addr, void* data, size_t n);

    // CortexMEmulator.call. record / recordOnTrigger nullopt keep the
    // previous setting, as Python's None does. maxRecord 0 = no limit. On
    // success *out (if given) receives the recorded rows. The run's own
    // texts are Python's ("emulation stopped at pc=... before returning ...",
    // "the recorded window passed N instructions; ...").
    Status call(uint32_t entry, const std::vector<int64_t>& args, std::optional<bool> record,
                std::optional<bool> recordOnTrigger, uint64_t maxInstructions, uint64_t maxRecord,
                Trace* out, const RunContext& ctx);
    // the same with a symbol (KeyError text when missing)
    Status call(const std::string& entry, const std::vector<int64_t>& args,
                std::optional<bool> record, std::optional<bool> recordOnTrigger,
                uint64_t maxInstructions, uint64_t maxRecord, Trace* out, const RunContext& ctx);

    // A ranged UC_HOOK_MEM_WRITE on [lo, hi] (Unicorn checks the access's
    // start address), added after the emulator's own hooks, so it runs
    // after them and before the store lands (install_bit_flip). No TB flush,
    // as Python's hook_add. It stays until the emulator is destroyed.
    using WriteHook = std::function<void(Emulator&, uint32_t addr, int size, int64_t value)>;
    bool addWriteHook(uint32_t lo, uint32_t hi, WriteHook fn);

    // decode (cached by pc, over live memory)
    const Decoded& decode(uint32_t pc, uint32_t sizeHint);

private:
    Emulator(const ElfImage& img, const Board& board);
    bool init(std::string& err);
    void hooksOn();
    void hooksOff();
    void resetLog();
    // reads regs into out (resized; its capacity is reused)
    void readRegs(const std::vector<int>& regs, std::vector<int64_t>& out);
    uint32_t insnSize(uint32_t pc);
    uint32_t spanEnd(uint32_t pc, int n);
    int countInsns(uint32_t lo, uint32_t hi);
    void finalizePending(std::optional<uint32_t> nextPc, bool returned = false);
    void fail(Status s);

    static void hookCode(uc_engine* uc, uint64_t address, uint32_t size, void* user);
    static void hookMem(uc_engine* uc, uc_mem_type type, uint64_t address, int size, int64_t value,
                        void* user);
    static void hookExtraWrite(uc_engine* uc, uc_mem_type type, uint64_t address, int size,
                               int64_t value, void* user);
    static bool hookUnmapped(uc_engine* uc, uc_mem_type type, uint64_t address, int size,
                             int64_t value, void* user);

    const ElfImage& img_;
    Board tc_;
    uc_engine* uc_ = nullptr;
    CsHandle cs_;
    bool hooksInstalled_ = false;
    uc_hook hooks_[3] = {};
    uc_hook unmappedHook_ = 0;
    struct ExtraHook {
        Emulator* emu;
        WriteHook fn;
        uc_hook h = 0;
    };
    std::vector<std::unique_ptr<ExtraHook>> extraHooks_;
    uint32_t allocPtr_ = 0;
    std::unordered_map<uint32_t, Decoded> decodeCache_;

    // recording state (CortexMEmulator attributes)
    bool record_ = true;
    bool recordOnTrigger_ = false;
    uint64_t maxRecord_ = 0;
    uint64_t rowCap_ = 0;            // memory cap on rows (0 = none)
    Trace cur_;
    uint64_t traceGen_ = 1;          // bumped whenever cur_ starts afresh (mnemonic ids)
    struct Pending {
        uint32_t address = 0, size = 0;
        const Decoded* entry = nullptr;
        std::vector<int64_t> vals, pre, mvals;
        int trigIssue = 0;
    };
    // the open row; its vectors keep their capacity from row to row
    Pending pending_;
    bool hasPending_ = false;
    std::vector<int64_t> res_;               // finalizePending's read-back
    std::vector<uint64_t> regBuf_;           // readRegs scratch
    std::vector<void*> regPtrs_;
    struct Beat { uint8_t access; uint32_t addr; int64_t data; };
    std::vector<Beat> pendMem_;
    std::optional<std::pair<uint32_t, uint32_t>> lastUnrecorded_;
    bool overflow_ = false;
    bool memOverflow_ = false;
    std::optional<uint32_t> itEnd_;
    std::optional<std::string> prevMnemonic_;
    std::optional<int64_t> fetchLine_;
    int triggerHigh_ = 0;
    cycles::M4State m4_;            // the measured model's carried state

    // run control
    Status hookStatus_;
    const RunContext* ctx_ = nullptr;
    uint64_t hookCalls_ = 0;
    bool cancelled_ = false;
};

} // namespace emu
