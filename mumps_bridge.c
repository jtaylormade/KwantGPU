// One non-distributed ZMUMPS solve. Indices are 1-based. RHS is overwritten.
#include <time.h>
#include "zmumps_c.h"

_Static_assert(sizeof(MUMPS_INT) == 4, "Expected 32-bit MUMPS indices");
_Static_assert(sizeof(ZMUMPS_COMPLEX) == 16, "Expected complex128");

static double seconds(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + 1e-9 * ts.tv_nsec;
}

int transport_solve(int n, int nnz, int *row, int *col, ZMUMPS_COMPLEX *a,
                    int nrhs, ZMUMPS_COMPLEX *rhs, int gpu, double *stats) {
    ZMUMPS_STRUC_C ctx = {0};
    ctx.job = -1;
    ctx.par = 1;
    ctx.sym = 0;
    ctx.comm_fortran = -987654;  // USE_COMM_WORLD with libmpiseq
    zmumps_c(&ctx);
    if (ctx.infog[0] < 0) return ctx.infog[0];

    ctx.icntl[0] = ctx.icntl[1] = ctx.icntl[2] = -1;
    ctx.icntl[3] = 0;
    ctx.icntl[6] = 5;   // METIS
    ctx.icntl[50] = gpu;  // ICNTL(51) before analysis and factorization
    ctx.cntl[0] = 0.01;
    ctx.n = n;
    ctx.nnz = nnz;
    ctx.irn = row;
    ctx.jcn = col;
    ctx.a = a;
    ctx.nrhs = nrhs;
    ctx.lrhs = n;
    ctx.rhs = rhs;
    int status = 0;
    for (int phase = 1; phase <= 3; ++phase) {
        ctx.job = phase;
        double start = seconds();
        zmumps_c(&ctx);
        stats[phase - 1] = seconds() - start;
        status = ctx.infog[0];
        if (status < 0) break;
        if (phase == 2) {
            stats[3] = ctx.rinfog[21];  // RINFOG(22) offloaded flops
            stats[4] = ctx.rinfog[22];  // RINFOG(23) offload time
            stats[5] = ctx.infog[10];   // largest front
            stats[6] = ctx.infog[6];    // actual ordering
        }
    }
    ctx.job = -2;
    zmumps_c(&ctx);
    return status;
}
