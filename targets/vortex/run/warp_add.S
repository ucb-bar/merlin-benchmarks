/* RV32 bare-metal Vortex smoke test. Uses a single four-thread warp. */
#include <VX_types.h>
    .section .text
    .globl _start
_start:
    li      a0, 1
    csrr    t0, VX_CSR_NUM_THREADS
    li      t1, 4
    bne     t0, t1, finish
    csrr    t0, VX_CSR_NUM_WARPS
    bne     t0, t1, finish

    li      t0, 15
    .insn r 0x0b, 0, 0, zero, t0, zero       /* tmc */
    csrr    a1, VX_CSR_THREAD_ID
    slli    a2, a1, 2
    la      t0, left
    la      t1, right
    la      t2, result
    add     t0, t0, a2
    add     t1, t1, a2
    add     t2, t2, a2
    lw      t3, 0(t0)
    lw      t4, 0(t1)
    add     t5, t3, t4
    sw      t5, 0(t2)
    fence   rw, rw

    /* Lane IDs 0,1,2,3 vote with bit zero. 2 must vote false. */
    .insn r 0x0b, 0, 1, a3, a1, zero         /* all */
    .insn r 0x0b, 1, 1, a4, a1, zero         /* any */
    .insn r 0x0b, 2, 1, a5, a1, zero         /* uniform */
    .insn r 0x0b, 3, 1, a6, a1, zero         /* ballot */
    li      t0, 5
    .insn r 0x0b, 0, 0, zero, t0, zero       /* only lanes 0 and 2 */
    .insn r 0x0b, 2, 1, a7, a1, zero         /* uniform */
    .insn r 0x0b, 3, 1, t6, a1, zero         /* ballot */
    li      t0, 1
    .insn r 0x0b, 0, 0, zero, t0, zero       /* single-lane validation */
    li      a0, 2
    bnez    a3, finish
    bne     a4, t0, finish
    bnez    a5, finish
    li      t1, 10
    bne     a6, t1, finish
    bne     a7, t0, finish
    bnez    t6, finish
    li      a0, 3
    la      t0, result
    la      t1, expected
    li      t2, 4
check:
    lw      t3, 0(t0)
    lw      t4, 0(t1)
    bne     t3, t4, finish
    addi    t0, t0, 4
    addi    t1, t1, 4
    addi    t2, t2, -1
    bnez    t2, check
    li      a0, 0
finish:
    li      t0, VX_MEM_IO_EXIT_CODE
    sw      a0, 0(t0)
    .insn r 0x0b, 7, 0, zero, zero, zero     /* wsync */
    .insn r 0x0b, 0, 0, zero, zero, zero     /* tmc zero */

    .section .data
    .balign 64
left:     .word 12, -1, 0x7fffffff, 0x80000000
right:    .word -5,  1, 1, -1
result:   .word -1, -1, -1, -1
#ifdef WRONG_EXPECTATION
expected: .word 7, 0, 0x80000000, 0x7ffffffe
#else
expected: .word 7, 0, 0x80000000, 0x7fffffff
#endif
