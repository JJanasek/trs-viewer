// The sca25519 target of the native emulator: numpy's RNG and the capture
// host's key draws against Python's vectors, capture folders planned as
// replay.plan_capture plans them (synthetic folders and, when present, the
// real captures), the dep-bit helpers, the lead-in and the native/Python
// choice for --capture.
#include "dep.h"
#include "npy.h"
#include "npz.h"
#include "target_registry.h"
#include "timeline_cli.h"

#include "../targets/sca25519/pcg64.h"
#include "../targets/sca25519/sca25519.h"
#include "../targets/sca25519/x25519_host.h"

#include <QCryptographicHash>
#include <QDir>
#include <QFile>
#include <QTemporaryDir>

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdlib>
#include <string>
#include <sys/stat.h>
#include <vector>

using namespace emu;
using namespace emu::sca25519;

namespace {

std::string home()
{
    const char* h = std::getenv("HOME");
    return h ? h : "";
}
std::string profFullElf() { return home() + "/sca25519/cw/sca25519_cw_st/sca25519_prof_full-CW308_SAM4S.elf"; }
std::string profLamElf() { return home() + "/sca25519/cw/sca25519_cw_st/sca25519_prof_lam_O0-CW308_SAM4S.elf"; }
std::string cap64() { return home() + "/sca/pico_capture/out/stock_ladder64_15k"; }
std::string capLam() { return home() + "/sca/ecc-repro/sam4s_lam_O0_200"; }
std::string hostDir() { return home() + "/sca25519/pico_capture"; }

bool exists(const std::string& p)
{
    struct stat st{};
    return ::stat(p.c_str(), &st) == 0;
}

std::string hex(const std::vector<uint8_t>& b)
{
    return QByteArray(reinterpret_cast<const char*>(b.data()), static_cast<int>(b.size())).toHex().toStdString();
}

std::vector<uint8_t> unhex(const std::string& s)
{
    const QByteArray b = QByteArray::fromHex(QByteArray::fromStdString(s));
    return std::vector<uint8_t>(b.begin(), b.end());
}

std::string sha256(const std::vector<uint8_t>& b)
{
    return QCryptographicHash::hash(QByteArray(reinterpret_cast<const char*>(b.data()), static_cast<int>(b.size())),
                                    QCryptographicHash::Sha256)
        .toHex()
        .toStdString();
}

std::string hex128(unsigned __int128 v)
{
    char b[40];
    std::snprintf(b, sizeof(b), "%016llx%016llx", static_cast<unsigned long long>(v >> 64),
                  static_cast<unsigned long long>(v));
    return b;
}

// a capture folder: meta.json plus labels.npz (uncompressed, as np.savez)
struct Capture {
    QTemporaryDir dir;
    std::vector<std::pair<std::string, std::vector<uint8_t>>> entries;
    template <typename T>
    void add(const std::string& name, const char* dtype, std::vector<int64_t> shape, const std::vector<T>& v)
    {
        entries.push_back({name + ".npy", buildNpy(dtype, shape, v.data(), v.size() * sizeof(T))});
    }
    std::string write(const std::string& meta)
    {
        QString err;
        EXPECT_TRUE(saveNpz(dir.path() + "/labels.npz", entries, err)) << err.toStdString();
        QFile f(dir.path() + "/meta.json");
        EXPECT_TRUE(f.open(QIODevice::WriteOnly));
        f.write(meta.data(), static_cast<qint64>(meta.size()));
        return dir.path().toStdString();
    }
};

CaptureRequest req(const std::string& cap, std::optional<int64_t> trace, std::optional<std::string> host = {})
{
    CaptureRequest r;
    r.capture = cap;
    r.trace = trace;
    r.hostDir = host;
    return r;
}

} // namespace

// ---- numpy's default_rng --------------------------------------------------

TEST(EmuPcg64, MatchesNumpyVectors)
{
    // native/ref/vectors.txt (SeedSequence pool, generate_state(8), PCG64
    // state, raw next64, integers(0,256,7) then (…,5) on one generator)
    struct V {
        unsigned __int128 seed;
        std::vector<uint32_t> pool, gen8;
        std::string state, inc;
        std::vector<uint64_t> raw;
        std::string u7, u5;
    };
    const std::vector<V> vs = {
        {0, {0xfe40eb07, 0x4f363a36, 0x4eb2009d, 0xc89a7aa7},
         {0xb0f478be, 0xdb2cd7e7, 0x2c71ba49, 0xabf4641a, 0x9d7b8d41, 0x20c6ed6d, 0x223c39d4, 0x2c4099de},
         "1aa1b5345996452d09585eb7a69561e3", "418ddadb3af71a82588133bc447873a9",
         {0xa30febcfd9c2825fULL, 0x4510bdf882d9d721ULL, 0x0a7d3da94ecde8b8ULL}, "5f82c2d9cfeb0f", "21d7d982f8"},
        {1, {0xa137e185, 0x0de2fab1, 0x950eae78, 0x54dd0a81},
         {0x6d6791ff, 0x672d8ee5, 0x4eb1072c, 0x8ae19ca1, 0x1322fc4a, 0x4915796d, 0xaba049bd, 0xd0cc2bdc},
         "9c5b484bfedb756c2a6e7d6f320fbc7e", "922af2da2645f895a19857b95740937b",
         {0x8306bdf37922e4ffULL, 0xf35196bbc152a866ULL, 0x24e7a4f608ec18cdULL}, "ffe42279f3bd06", "66a852c1bb"},
        {3735928559u, {0x3a1cda67, 0x837ba706, 0x30f658d6, 0x85d6949f},
         {0x2a43b469, 0x9418c763, 0xf09db92e, 0xec7a28fc, 0x2cb8b0e2, 0x7064c39f, 0xdc4c09df, 0x06445652},
         "6a54ed6788123dbc9cf550d186e00da0", "e0c9873e597161c40c88aca5b89813bf",
         {0x597f5c2921aed90cULL, 0x9feb288b576d7ec1ULL, 0xdefe6dc8216fc632ULL}, "0cd9ae21295c7f", "c17e6d578b"},
        {(static_cast<unsigned __int128>(1) << 40) + 5, {0x9d1074f4, 0xcce4e184, 0xceb91484, 0xbbf9d350},
         {0xe08a170b, 0xdae41755, 0x7ecdcb2c, 0x8415abe8, 0x4b9118d0, 0x2525c5b4, 0x3392bed3, 0x42c2793f},
         "d972711564fcbcf2a1511cb73ed6e086", "4a4b8b68972231a08584f27e67257da7",
         {0x01369aef039fedebULL, 0x5f61b40473314316ULL, 0x9654aaeeea6ebe77ULL}, "ebed9f03ef9a36", "1643317304"},
    };
    for (const V& v : vs) {
        SeedSequence ss(v.seed);
        EXPECT_EQ(std::vector<uint32_t>(ss.pool(), ss.pool() + 4), v.pool);
        EXPECT_EQ(ss.generateState(8), v.gen8);
        Pcg64 a(v.seed);
        EXPECT_EQ(hex128(a.state()), v.state);
        EXPECT_EQ(hex128(a.inc()), v.inc);
        for (uint64_t r : v.raw)
            EXPECT_EQ(a.next64(), r);
        Pcg64 b(v.seed);
        EXPECT_EQ(hex(b.bytes(7)), v.u7);
        EXPECT_EQ(hex(b.bytes(5)), v.u5);
    }
}

TEST(EmuPcg64, HalfWordPersistsAcrossCalls)
{
    // integers(0,256,4) uses a low half; the next call starts on the held high half
    Pcg64 a(0), b(0);
    const uint64_t r = b.next64();
    EXPECT_EQ(hex(a.bytes(4)), hex(std::vector<uint8_t>{uint8_t(r), uint8_t(r >> 8), uint8_t(r >> 16), uint8_t(r >> 24)}));
    EXPECT_EQ(hex(a.bytes(1)), hex(std::vector<uint8_t>{uint8_t(r >> 32)}));
    EXPECT_EQ(hex(a.bytes(1)), hex(std::vector<uint8_t>{uint8_t(b.next64())}));
}

// ---- x25519_host ------------------------------------------------------------

TEST(EmuX25519Host, HostSeed0Draws)
{
    // pico order: key draw 0, then trace 0's point
    Pcg64 rng(0);
    const StaticKey k = genStaticKey(rng);
    EXPECT_EQ(hex(int2le(k.k1)), hex(unhex("5882c2d9cfeb0fa321d7d982f8bd1045b8e8cd4ea93d7d0a1df04213b6273b44")));
    EXPECT_EQ(hex(int2le(k.b)).substr(0, 16), "3b51de2c787a32d0");
    EXPECT_EQ(hex(int2le(k.staticKey)), "5bf0dfff2b3b6d17840e1ae880c656077abfa58ef994f14c5519319a0effd105");
    EXPECT_EQ(hex(int2le(k.Rx)), hex(unhex("ea485c923299cc1d757e30a4ae4b9cc0d302b9243387732edd4ec166578c9d4e")));
    EXPECT_EQ(sha256(k.deviceBytes()), "2c2b97b2456e63de0ed90d370f74069a2d8a15c50c643dfd69156b04107fc72c");
    EXPECT_EQ(hex(drawPoint(rng)), "a302110b99c97b8af025239f50f8489b8ec55f6140e42321ea5034f29d63f323");
    // keys only (HostKeyReplay)
    Pcg64 keys(0);
    const char* want[] = {"5bf0dfff2b3b6d17840e1ae880c656077abfa58ef994f14c5519319a0effd105",
                          "8fe628c5c2ec10488245a99a3c84b09189e2e037f4fb9c9cfdf19e154aa1b90d",
                          "750aced20a9809920bd28b3b28155802941209eb07f798d0f3436f7860470f00"};
    for (const char* w : want)
        EXPECT_EQ(hex(int2le(genStaticKey(keys).staticKey)), w);
}

TEST(EmuX25519Host, ModL)
{
    // L itself reduces to 0, L + 5 to 5; the inverse of 2 times 2 is 1
    const U256 L = {0x5812631A5CF5D3EDULL, 0x14DEF9DEA2F79CD6ULL, 0, 0x1000000000000000ULL};
    EXPECT_EQ(modL(L), (U256{0, 0, 0, 0}));
    U256 l5 = L;
    l5[0] += 5;
    EXPECT_EQ(modL(l5), (U256{5, 0, 0, 0}));
    EXPECT_EQ(mulModL(invModL(U256{2, 0, 0, 0}), U256{2, 0, 0, 0}), (U256{1, 0, 0, 0}));
    // the base point's x is 9
    EXPECT_EQ(pointMulBase(U256{1, 0, 0, 0}).x, (U256{9, 0, 0, 0}));
    EXPECT_TRUE(pointMulBase(U256{0, 0, 0, 0}).inf);
}

// ---- plan_capture -----------------------------------------------------------

TEST(EmuCapturePlan, SyntheticPicoFixedPoint)
{
    // planned by Python's plan_capture (trace 2): gap fill with the fixed
    // point, labels_row trimming (r_prep), the lam alias skipped when all zero
    Capture c;
    std::vector<uint8_t> pt(96, 0), rp(96, 0), x0(96, 0), lam(96, 0);
    for (int i = 0; i < 32; ++i) {
        pt[i] = static_cast<uint8_t>(1 + i);
        pt[64 + i] = static_cast<uint8_t>(33 + i);
    }
    for (int k = 0; k < 3; ++k) {
        for (int i = 0; i < 12; ++i)
            rp[k * 32 + i] = static_cast<uint8_t>(k + 1);
        for (int i = 0; i < 32; ++i)
            x0[k * 32 + i] = static_cast<uint8_t>(k);
    }
    c.add("point", "|u1", {3, 32}, pt);
    c.add("ok", "|u1", {3}, std::vector<uint8_t>{1, 0, 1});
    c.add("retval", "<i4", {3}, std::vector<int32_t>{-1, 0, 7});
    c.add("r_prep", "|u1", {3, 32}, rp);
    c.add("lam", "|u1", {3, 32}, lam);
    c.add("x0", "|u1", {3, 32}, x0);
    const std::string dir = c.write(R"({"region": "ladder", "iter_first": 10, "iter_last": 8, "key_mode": "none", )"
                                    R"("point_mode": "fixed", "dev_seed": 5})");
    ReplayPlan p;
    ASSERT_TRUE(planCapture(req(dir, 2), p));
    EXPECT_EQ(planIdentity(p), "ed46de5088f00e3fe71b04daedaa25d6c0ed3ae70352c3e11c93494bc35f8fda");
    EXPECT_EQ(p.mode, "pico-sequential");
    EXPECT_EQ(p.runs(), 3u);
    ASSERT_EQ(p.notes.size(), 1u);
    EXPECT_EQ(p.notes[0], "traces 1 were not recorded; their points were filled in with the fixed point");
    ASSERT_EQ(p.labelsRow.size(), 3u);
    EXPECT_EQ(p.labelsRow[0].first, "r_prep");
    EXPECT_EQ(hex(p.labelsRow[0].second), "030303030303030303030303");
    EXPECT_EQ(hex(p.labelsRow[1].second), "07000000");
    EXPECT_EQ(p.labelsRow[2].first, "x0");
    EXPECT_EQ(hex(p.points[1]).substr(0, 8), "01020304");
    EXPECT_EQ(p.entry(), "crypto_scalarmult_curve25519");
    // the default trace is the first ok one
    ASSERT_TRUE(planCapture(req(dir, std::nullopt), p));
    EXPECT_EQ(p.trace, 0);
    Status st = planCapture(req(dir, 3), p);
    EXPECT_EQ(st.pyType, "SystemExit");
    EXPECT_EQ(st.message, dir + ": trace 3 is out of range, the capture has 3 traces (0..2)");
    st = planCapture(req(dir, 1), p);
    EXPECT_EQ(st.message, dir + ": trace 1 was not recorded (its labels are all zero and it is not ok)");
}

TEST(EmuCapturePlan, Errors)
{
    QTemporaryDir empty;
    ReplayPlan p;
    Status st = planCapture(req(empty.path().toStdString(), 0), p);
    EXPECT_EQ(st.message, empty.path().toStdString() + ": no meta.json, not a capture folder");
    Capture c;
    c.add("point", "|u1", {1, 32}, std::vector<uint8_t>(32, 1));
    const std::string dir = c.write(R"({"region": "bogus"})");
    st = planCapture(req(dir, 0), p);
    EXPECT_EQ(st.message, dir + "/meta.json: trigger region 'bogus' is not one of ['final', 'full', 'init', "
                                "'keyupdate', 'ladder', 'ladder64', 'lambda', 'prep']");
}

TEST(EmuCapturePlan, SyntheticStaticAndPerTraceSeed)
{
    if (!exists(hostDir() + "/x25519_host.py"))
        GTEST_SKIP() << "x25519_host.py not on this machine";
    {
        // static-sequential, host key, base point: init blob, sanity run
        Capture c;
        std::vector<uint8_t> pt(64, 0), sk(64, 0);
        pt[0] = pt[32] = 9;
        const auto k0 = unhex("5bf0dfff2b3b6d17840e1ae880c656077abfa58ef994f14c5519319a0effd105");
        std::copy(k0.begin(), k0.end(), sk.begin());
        c.add("point", "|u1", {2, 32}, pt);
        c.add("ok", "|u1", {2}, std::vector<uint8_t>{1, 1});
        c.add("seed", "<i8", {2}, std::vector<int64_t>{-1, -1});
        c.add("static_key", "|u1", {2, 32}, sk);
        const std::string dir = c.write(R"({"region": "ladder64", "iter_first": 62, "iter_last": 60, )"
                                        R"("key_mode": "host", "point_mode": "base", "dev_seed": 7, "host_seed": 0})");
        ReplayPlan p;
        ASSERT_TRUE(planCapture(req(dir, 1, hostDir()), p));
        EXPECT_EQ(planIdentity(p), "62c5863b4f0a5d3f1e27c590b77b387a1f4c805a7e5d0d3c54c1c8e4b62f2d24");
        EXPECT_EQ(p.mode, "static-sequential");
        EXPECT_TRUE(p.sanityRun);
        EXPECT_EQ(p.initBlobs.size(), 1u);
        EXPECT_EQ(p.key, "host draw 0");
    }
    {
        // per-trace-seed, random key: one run, the key aligned by static_key
        Capture c;
        std::vector<uint8_t> pt(64, 0), sk;
        pt[0] = pt[32] = 9;
        for (const char* h : {"8fe628c5c2ec10488245a99a3c84b09189e2e037f4fb9c9cfdf19e154aa1b90d",
                              "750aced20a9809920bd28b3b28155802941209eb07f798d0f3436f7860470f00"}) {
            const auto b = unhex(h);
            sk.insert(sk.end(), b.begin(), b.end());
        }
        c.add("point", "|u1", {2, 32}, pt);
        c.add("ok", "|u1", {2}, std::vector<uint8_t>{1, 1});
        c.add("seed", "<i8", {2}, std::vector<int64_t>{100, -1});
        c.add("static_key", "|u1", {2, 32}, sk);
        const std::string dir = c.write(R"({"region": "ladder", "iter_first": 251, "iter_last": 251, )"
                                        R"("key_mode": "random", "point_mode": "base", "dev_seed": 50, )"
                                        R"("host_seed": 0, "reseed": "increment"})");
        ReplayPlan p;
        ASSERT_TRUE(planCapture(req(dir, 1, hostDir()), p));
        EXPECT_EQ(planIdentity(p), "1fcf496292aaf227d3450bec70ec44a35fbf4cd6a305dfe93a01d07e572dde23");
        EXPECT_EQ(p.mode, "per-trace-seed");
        EXPECT_EQ(p.runs(), 1u);
        ASSERT_TRUE(p.seed.has_value());
        EXPECT_EQ(*p.seed, 51);
        EXPECT_EQ(p.key, "host draw 2");
        EXPECT_TRUE(p.devSeed.isNull());
    }
}

TEST(EmuCapturePlan, RealCaptures)
{
    if (!exists(cap64() + "/meta.json") || !exists(profFullElf()) || !exists(hostDir() + "/x25519_host.py"))
        GTEST_SKIP() << "the ladder64 capture or its ELF/host file is not on this machine";
    CaptureRequest r = req(cap64(), 0);
    r.elf = profFullElf();
    ReplayPlan p;
    ASSERT_TRUE(planCapture(r, p));
    EXPECT_EQ(planIdentity(p), "04a7f93613f85d878a864f7ff6a0e82f182b989df8eda15e53b3f85a95738e74");
    EXPECT_EQ(p.labelsRow.size(), 9u);
    EXPECT_EQ(p.key, "host draw 0");
    EXPECT_EQ(sha256(p.keyBlobs[0][0]), "2c2b97b2456e63de0ed90d370f74069a2d8a15c50c643dfd69156b04107fc72c");
    r.trace = 2;
    ASSERT_TRUE(planCapture(r, p));
    EXPECT_EQ(planIdentity(p), "0895d0fe69e66fcc40a0f23724b23cd64bbd9123bc4c588303c5da032ca43683");
    if (exists(capLam() + "/meta.json") && exists(profLamElf())) {
        CaptureRequest l = req(capLam(), 0);
        l.elf = profLamElf();
        ASSERT_TRUE(planCapture(l, p));
        EXPECT_EQ(planIdentity(p), "358957dac8806eedda9c3ae3b3ba92decc591f008ff21972326b4abcaf471fb3");
        ASSERT_EQ(p.labelsRow.size(), 3u);
        EXPECT_EQ(p.labelsRow[1].first, "lambda");   // from 'lam'
    }
}

// A labels.npz array the native reader can't read (a dtype it doesn't parse,
// or Fortran order) stops planCapture itself: the drop-in CLI plans without
// asking captureNativeOk first. It used to read the empty payload (a crash) or
// slice Fortran-order rows as C order.
TEST(EmuCapturePlan, UnreadableLabelsAreRefused)
{
    auto base = [](Capture& c) {
        c.add("point", "|u1", {2, 32}, std::vector<uint8_t>(64, 1));
    };
    const std::string meta = R"({"region": "ladder", "key_mode": "none", "point_mode": "fixed"})";
    ReplayPlan p;
    std::string why;
    {   // big-endian ok: np.load reads it, the native reader doesn't
        Capture c;
        base(c);
        c.add("ok", ">i8", {2}, std::vector<int64_t>{0, 0});
        const std::string dir = c.write(meta);
        const Status st = planCapture(req(dir, 0), p);
        EXPECT_EQ(st.pyType, "NotImplementedError");
        EXPECT_NE(st.message.find("labels.npz's ok has a dtype"), std::string::npos) << st.message;
        EXPECT_NE(st.message.find(">i8"), std::string::npos) << st.message;
        EXPECT_FALSE(captureNativeOk(req(dir, 0), why));
    }
    {   // a big-endian seed, read on the per-trace path
        Capture c;
        base(c);
        c.add("seed", ">i8", {2}, std::vector<int64_t>{0, 0});
        const Status st = planCapture(req(c.write(meta), 0), p);
        EXPECT_EQ(st.pyType, "NotImplementedError");
        EXPECT_NE(st.message.find("labels.npz's seed"), std::string::npos) << st.message;
    }
    {   // a Fortran-order 2-D label: rowBytes would slice it as C order
        Capture c;
        base(c);
        c.add("r_prep", "|u1", {2, 32}, std::vector<uint8_t>(64, 3));
        std::vector<uint8_t>& npy = c.entries.back().second;
        const std::string from = "'fortran_order': False", to = "'fortran_order': True ";
        auto at = std::search(npy.begin(), npy.end(), from.begin(), from.end());
        ASSERT_NE(at, npy.end());
        std::copy(to.begin(), to.end(), at);
        const std::string dir = c.write(meta);
        const Status st = planCapture(req(dir, 0), p);
        EXPECT_EQ(st.pyType, "NotImplementedError");
        EXPECT_NE(st.message.find("labels.npz's r_prep is a Fortran-order array"), std::string::npos) << st.message;
        EXPECT_FALSE(captureNativeOk(req(dir, 0), why));
    }
    {   // the same folders with readable arrays plan
        Capture c;
        base(c);
        c.add("ok", "<i8", {2}, std::vector<int64_t>{1, 1});
        c.add("r_prep", "|u1", {2, 32}, std::vector<uint8_t>(64, 3));
        ASSERT_TRUE(planCapture(req(c.write(meta), 0), p));
    }
}

TEST(EmuCapturePlan, NativeOnlyWithTheKnownHostFile)
{
    if (!exists(cap64() + "/meta.json"))
        GTEST_SKIP() << "the ladder64 capture is not on this machine";
    std::string why;
    CaptureRequest r = req(cap64(), 0, hostDir());
    if (exists(hostDir() + "/x25519_host.py"))
        EXPECT_TRUE(captureNativeOk(r, why)) << why;
    QTemporaryDir other;
    QFile f(other.path() + "/x25519_host.py");
    ASSERT_TRUE(f.open(QIODevice::WriteOnly));
    f.write("# another host key generator\n");
    f.close();
    r.hostDir = other.path().toStdString();
    EXPECT_FALSE(captureNativeOk(r, why));
    EXPECT_NE(why.find("x25519_host.py"), std::string::npos) << why;
    // through the front door: Auto then picks Python
    TimelineRequest t;
    std::string err;
    ASSERT_EQ(parseTimelineArgs({"x.elf", "--capture", cap64(), "--host-dir", other.path().toStdString()}, t, err), 0);
    EXPECT_FALSE(supportsNatively(t, why));
}

TEST(EmuCapturePlan, TargetsRegistered)
{
    ASSERT_NE(firmwareTarget("sca25519"), nullptr);
    ASSERT_NE(firmwareTarget("aes"), nullptr);
    EXPECT_TRUE(firmwareTarget("sca25519")->supportsCapture());
    EXPECT_FALSE(firmwareTarget("aes")->supportsCapture());
    EXPECT_EQ(captureTarget(), firmwareTarget("sca25519"));
}

// ---- dep helpers ------------------------------------------------------------

TEST(EmuDep, ParseDepBits)
{
    std::vector<int64_t> b;
    std::string err;
    ASSERT_TRUE(parseDepBits("auto", 62, 60, b, err));
    EXPECT_EQ(b, (std::vector<int64_t>{62, 61, 60}));
    ASSERT_TRUE(parseDepBits("60-62, 61", 62, 60, b, err));
    EXPECT_EQ(b, (std::vector<int64_t>{60, 61, 62}));
    EXPECT_FALSE(parseDepBits("x", 62, 60, b, err));
    EXPECT_EQ(err, "--dep-bits 'x': expected auto or bits like 62,61 or 62-60");
    EXPECT_FALSE(parseDepBits("63,59", 62, 60, b, err));
    EXPECT_EQ(err, "--dep-bits: 63, 59 not among the recorded iterations 62..60");
}

TEST(EmuDep, RowsSplitMerge)
{
    auto mk = [](std::vector<uint32_t> pcs) {
        Trace t;
        for (uint32_t pc : pcs) {
            TraceRow r;
            r.pc = pc;
            r.cycles = 1;
            t.rows.push_back(r);
        }
        return t;
    };
    Trace base = mk({0, 2, 4, 6, 8}), flip = mk({0, 2, 4, 10, 12});
    base.rows[1].res = 5;            // a value change
    base.rows[2].addr = 0x100;       // an address change
    flip.beats.push_back({0, 1, 0x20, 1});
    base.beats.push_back({0, 1, 0x20, 2});   // the same beat address, another value
    EXPECT_EQ(depSplit(base, flip), std::optional<size_t>(3));
    const auto tags = depRows(base, flip, 0, 5);
    EXPECT_EQ(tags, (std::vector<std::string>{"v", "v", "c", "", ""}));
    std::vector<std::string> acc(5);
    mergeDep(acc, tags, 62);
    mergeDep(acc, depRows(base, flip, 2, 3), 61);
    EXPECT_EQ(acc, (std::vector<std::string>{"v62", "v62", "c62 c61", "", ""}));
    // only within [lo, hi)
    EXPECT_EQ(depRows(base, flip, 1, 2), (std::vector<std::string>{"", "v", "c", "", ""}));
    EXPECT_EQ(depSplit(base, base), std::nullopt);
    EXPECT_EQ(depSplit(base, mk({0, 2})), std::optional<size_t>(2));
}

// ---- lead-in ------------------------------------------------------------------

TEST(EmuLeadIn, MatchesPython)
{
    // scripts/lead_in.py: target_for + _stack_from_elf + _free_return_magic
    // (the board's own strict_window), 78/79 and 257/258
    struct E {
        std::string elf;
        int64_t point, base;
    };
    int ran = 0;
    for (const E& e : {E{profFullElf(), 78, 79}, E{profLamElf(), 257, 258}}) {
        ElfImage img;
        std::string err;
        if (!ElfImage::load(e.elf, img, err))
            continue;
        Board b;
        ASSERT_TRUE(resolveBoard(img, nullptr, std::nullopt, std::nullopt, b, err)) << err;
        EXPECT_EQ(leadInCycles(img, b, "crypto_scalarmult_curve25519", true), std::optional<int64_t>(e.point));
        EXPECT_EQ(leadInCycles(img, b, "crypto_scalarmult_base_curve25519", false), std::optional<int64_t>(e.base));
        // the timeline's run target has the strict window, which drops the
        // raising store's fetch-line cycle: one less, in Python too (77/78,
        // 256/257)
        Board s;
        ASSERT_TRUE(resolveBoard(img, nullptr, true, std::nullopt, s, err)) << err;
        EXPECT_EQ(leadInCycles(img, s, "crypto_scalarmult_curve25519", true), std::optional<int64_t>(e.point - 1));
        EXPECT_EQ(leadInCycles(img, s, "crypto_scalarmult_base_curve25519", false), std::optional<int64_t>(e.base - 1));
        ++ran;
    }
    if (!ran)
        GTEST_SKIP() << "the sca25519 ELFs are not on this machine";
}

// ---- a replay that fails in a pre-run (R5) ----------------------------------

TEST(EmuCaptureRun, PreRunLimit)
{
    if (!exists(capLam() + "/meta.json") || !exists(profLamElf()) || !exists(hostDir() + "/x25519_host.py"))
        GTEST_SKIP() << "the lambda capture or its ELF is not on this machine";
    QTemporaryDir out;
    const std::string csv = out.path().toStdString() + "/x.csv";
    TimelineRequest t;
    std::string err;
    ASSERT_EQ(parseTimelineArgs({profLamElf(), "--capture", capLam(), "--trace", "1", "--window", "gate", "--out", csv},
                                t, err),
              0);
    RunContext ctx;
    std::string summary;
    Status st;
    EXPECT_EQ(runTimeline(t, ctx, summary, st), 1);
    EXPECT_EQ(st.pyType, "RuntimeError");
    EXPECT_EQ(st.message, "emulation stopped at pc=0x00402144 before returning (instruction limit 2000000 "
                          "reached?); the trace would be silently truncated");
    EXPECT_FALSE(exists(csv));
}
