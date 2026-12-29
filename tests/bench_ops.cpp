// Cycles per instruction of the ones that matter for the activation function, measured on one core.
#include <chrono>
#include <cstdio>
#include <time.h>
#include <arm_neon.h>
static double now() { timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
static double mhz() {
    double best = 1e9;
    for (int r = 0; r < 5; r++) {
        const double t = now();
        uint64_t n = 4000000, x = 1;
        asm volatile("1: add %1,%1,%1\n add %1,%1,%1\n add %1,%1,%1\n add %1,%1,%1\n add %1,%1,%1\n add %1,%1,%1\n add %1,%1,%1\n add %1,%1,%1\n subs %0,%0,#1\n b.ne 1b" : "+r"(n), "+r"(x)::"cc");
        const double d = now() - t;
        if (d < best) best = d;
    }
    return 4e6 * 8 / best / 1e6;
}
// 24 copies on independent registers v0..v23, constants in v24..v31
#define R8(M, o) M(0##o) 
#define ALL(X) X(0) X(1) X(2) X(3) X(4) X(5) X(6) X(7) X(8) X(9) X(10) X(11) X(12) X(13) X(14) X(15) X(16) X(17) X(18) X(19) X(20) X(21) X(22) X(23)
#define CLOB "v0","v1","v2","v3","v4","v5","v6","v7","v8","v9","v10","v11","v12","v13","v14","v15","v16","v17","v18","v19","v20","v21","v22","v23","v24","v25","v26","v27","v28","v29","v30","v31"
#define BENCH(name, X) { double best = 1e9; for (int r = 0; r < 7; r++) { uint64_t n = 200000; const double t = now(); \
    asm volatile("fmov v24.8h, #1.0\n fmov v25.8h, #2.0\n movi v26.16b, #3\n movi v27.16b, #5\n fmov v28.8h, #1.5\n fmov v29.8h, #1.25\n movi v30.16b, #7\n movi v31.16b, #9\n" \
                 "1:\n" ALL(X) "subs %0, %0, #1\n b.ne 1b" : "+r"(n)::CLOB, "cc"); \
    const double d = now() - t; if (d < best) best = d; } \
    printf("  %-34s %.3f cycles\n", name, best * f * 1e6 / 200000 / 24); }
#define MOV(i) "mov v" #i ".16b, v24.16b\n"
#define MOVFMLA(i) "mov v" #i ".16b, v24.16b\n fmla v" #i ".8h, v25.8h, v28.8h\n"
#define FMLA(i) "fmla v" #i ".8h, v24.8h, v25.8h\n"
#define FMUL(i) "fmul v" #i ".8h, v24.8h, v25.8h\n"
#define FADD(i) "fadd v" #i ".8h, v24.8h, v25.8h\n"
#define FMIN(i) "fmin v" #i ".8h, v24.8h, v25.8h\n"
#define FABS(i) "fabs v" #i ".8h, v24.8h\n"
#define FABD(i) "fabd v" #i ".8h, v24.8h, v25.8h\n"
#define TBL1(i) "tbl v" #i ".16b, {v24.16b}, v26.16b\n"
#define TBL2(i) "tbl v" #i ".16b, {v24.16b, v25.16b}, v26.16b\n"
#define TBL3(i) "tbl v" #i ".16b, {v24.16b, v25.16b, v26.16b}, v27.16b\n"
#define TBL4(i) "tbl v" #i ".16b, {v24.16b, v25.16b, v26.16b, v27.16b}, v28.16b\n"
#define SLI(i) "sli v" #i ".8h, v24.8h, #8\n"
#define SHL(i) "shl v" #i ".8h, v24.8h, #8\n"
#define ORRI(i) "orr v" #i ".8h, #16, lsl #8\n"
#define ADDI(i) "add v" #i ".8h, v24.8h, v25.8h\n"
#define AND(i) "and v" #i ".16b, v24.16b, v25.16b\n"
#define UMIN(i) "umin v" #i ".8h, v24.8h, v25.8h\n"
#define UQSHL(i) "uqshl v" #i ".8h, v24.8h, #1\n"
#define MLA(i) "mla v" #i ".8h, v24.8h, v25.8h\n"
#define TRN(i) "trn1 v" #i ".16b, v24.16b, v25.16b\n"
#define FCVTZU(i) "fcvtzu v" #i ".8h, v24.8h\n"
#define FCVTZUF(i) "fcvtzu v" #i ".8h, v24.8h, #3\n"
#define FRECPE(i) "frecpe v" #i ".8h, v24.8h\n"
#define FRECPS(i) "frecps v" #i ".8h, v24.8h, v25.8h\n"
#define FDIV(i) "fdiv v" #i ".8h, v24.8h, v25.8h\n"
#define FMLAL(i) "fmlal v" #i ".4s, v24.4h, v25.4h\n"
int main() {
    double f = mhz();
    printf("%.0f MHz\n", f);
    BENCH("mov", MOV) BENCH("mov + fmla (pair)", MOVFMLA) BENCH("fmla", FMLA) BENCH("fmul", FMUL) BENCH("fadd", FADD) BENCH("fmin", FMIN) BENCH("fabs", FABS) BENCH("fabd", FABD)
    BENCH("tbl, 1 register", TBL1) BENCH("tbl, 2 registers", TBL2) BENCH("tbl, 3 registers", TBL3) BENCH("tbl, 4 registers", TBL4)
    BENCH("sli", SLI) BENCH("shl", SHL) BENCH("orr immediate", ORRI) BENCH("add", ADDI) BENCH("and", AND) BENCH("umin", UMIN) BENCH("uqshl", UQSHL) BENCH("mla", MLA) BENCH("trn1", TRN)
    BENCH("fcvtzu", FCVTZU) BENCH("fcvtzu, fraction bits", FCVTZUF) BENCH("frecpe", FRECPE) BENCH("frecps", FRECPS) BENCH("fdiv", FDIV)
}
