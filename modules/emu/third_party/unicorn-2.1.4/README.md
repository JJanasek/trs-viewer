# unicorn 2.1.4 public headers

The twelve public headers of unicorn 2.1.4 (`UC_API_MAJOR/MINOR/PATCH` =
2/1/4), copied unchanged from the sca-sim-trace venv
(`.venv/lib/python3.14/site-packages/unicorn/include/unicorn/`, the unicorn
2.1.4 wheel, identical to upstream tag 2.1.4). `unicorn.h` includes every
architecture header, so all twelve are needed.

The native emulator (modules/emu) links the venv's static `libunicorn.a`
of the same version; `module.cmake` checks the version with `try_run`.

## Licence

unicorn is licensed under the GPLv2 (nine of these headers say LGPLv2,
s390x.h and tricore.h carry no notice; the library is GPLv2; unicorn's COPYING
and COPYING.LGPL2 are not in the venv wheel, so they are vendored here from
upstream tag 2.1.4 and installed next to trs-capstone.so). trs-viewer itself is MIT, but a binary built with the
native emulator (`TRS_NATIVE_EMU` AUTO when found, or ON) links unicorn and
is therefore covered by the GPLv2. Configure with `-DTRS_NATIVE_EMU=OFF` to
build without it; the timeline then runs sca-sim-trace through Python.

## sha256

Headers (include/unicorn/) and licence files
(https://raw.githubusercontent.com/unicorn-engine/unicorn/2.1.4/COPYING, .../COPYING.LGPL2):

```
6f04ae8364d0079a192b14635f4b1da294ce18724c034c39a6a41d1b09df6100  COPYING
b7993225104d90ddd8024fd838faf300bea5e83d91203eab98e29512acebd69c  COPYING.LGPL2
7fc1a00cfe6234ea8859026e4e27cb625e4cecedbc95a06bec9c694137831981  arm64.h
de68a0b8f91035baa32cf76fdbd677a16dac433e93c75b084ecd0eeef67be7de  arm.h
1511ee296557a3de03f71e25b1378761dc7213bfb2f5b2df7aa2d3ef8722b449  m68k.h
f6a8d3a5056330a7431954cfe19ec1b4927fa0e8f0a9d83ceac8aeeb98a2a030  mips.h
10ec4c482940d039fcbbf2f7e5791d3dc3f991f0a3c5b16e22f378ae1829fdde  platform.h
2645d9f4448ab0c1ff28d2096262335d53a9479f210567d546cd76de85dbd530  ppc.h
c2efc0644c236feca3f17e2957a28149498b9f6e06772ced7e11204797fd0327  riscv.h
43ba5d9eed2495ae129da50a8e3f59902d05dc4601bfad12d2b3f4454953d0b4  s390x.h
f30427a1738b7bc9c46dd00cee2097ae375f95ad8db9c386f3d61a14574b3624  sparc.h
053f337160ab3b0cb29bc564e301950fed4c2f93bde50918a3d428b85d0a3f45  tricore.h
66fdf8f39df34e507a163eb550549669cec3399c2103b8dc84bc4131f600e55a  unicorn.h
6b01b368f4d1bd0e0ac93a6107cd2edb3b5abfef578f94bf82a00e0ae34ed76f  x86.h
```
