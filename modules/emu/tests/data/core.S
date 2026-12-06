@ Test program for test_emu_core (assembled by tools/core_ref.py, which
@ runs it through scasim's CortexMEmulator under several boards and stores
@ every recorded row in core_ref.json). Linked at 0x00400000 (SAM4S flash).
@ It raises the SAM4S trigger (PIOA_SODR, pin 7), runs loads that pipeline,
@ a flash literal load, cbz/cbnz taken and not, a call with multiplies and
@ a divide, IT blocks whose first or last instruction is skipped, a pc
@ write by pop, lowers the trigger (PIOA_CODR) and returns.
    .syntax unified
    .thumb
    .cpu cortex-m4
    .global core
    .type core, %function
core:
    push    {r4-r7, lr}
    ldr     r4, =0x400E0E00
    movs    r5, #0x80
    str     r5, [r4, #0x30]
    adr     r1, table
    ldr     r2, [r1]
    ldr     r3, [r1, #4]
    ldrd    r6, r7, [r1]
    adds    r0, r2, r3
    cbz     r0, 1f
    nop
1:  movs    r0, #0
    cbnz    r0, 2f
    cbz     r0, 2f
    nop
2:  movs    r0, #7
    movs    r1, #3
    bl      sub
    cmp     r0, #21
    itte    eq
    addeq   r0, r0, #1
    addeq   r0, r0, #1
    addne   r0, r0, #5
    ite     ne
    movne   r1, #9
    moveq   r1, #8
    ldr     r2, =0x20000100
    str     r0, [r2]
    strh    r1, [r2, #6]
    ldrb    r3, [r2, #1]
    b       3f
    nop
3:  str     r5, [r4, #0x34]
    adds    r0, r0, r1
    pop     {r4-r7, pc}

    .type sub, %function
sub:
    push    {r4, lr}
    mul     r4, r0, r1
    umull   r2, r3, r0, r1
    umlal   r2, r3, r4, r1
    udiv    r0, r4, r1
    muls    r0, r1, r0
    pop     {r4, pc}
    .size sub, . - sub
    .align 2
table:
    .word   0x00000001, 0x00000002
    .ltorg
    .size core, . - core
