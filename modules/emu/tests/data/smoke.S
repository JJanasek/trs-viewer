@ Smoke-test program for test_emu_smoke (assembled by tools/smoke_ref.py,
@ which stores its bytes and Python's hook log in smoke_ref.json).
    .syntax unified
    .thumb
    .cpu cortex-m4
    .global f
    .type f, %function
f:
    push    {r4, lr}
    movs    r0, #5
    adds    r1, r0, #3
    ldr     r2, =0x20000100
    str     r1, [r2]
    ldr     r3, [r2]
    strd    r0, r1, [r2, #8]
    ldrd    r4, r3, [r2, #8]
    cmp     r0, #5
    ite     eq
    moveq   r4, #7
    .global skip1
skip1:
    movne   r4, #9
    it      ne
    .global skip2
skip2:
    addne   r4, r4, #1
    mul     r0, r1, r4
    umull   r2, r3, r0, r1
    push    {r0, r1}
    pop     {r0, r1}
    pop.w   {r4, lr}
    bx      lr
    .ltorg
    .size f, . - f
