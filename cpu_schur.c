// Python owns the zeroed context and keeps the one-based pattern alive.
#include "zmumps_c.h"

_Static_assert(sizeof(MUMPS_INT) == 4, "Expected 32-bit MUMPS indices");
_Static_assert(sizeof(ZMUMPS_COMPLEX) == 16, "Expected complex128");

int cpu_schur_context_size(void) {
    return sizeof(ZMUMPS_STRUC_C);
}

static int run(ZMUMPS_STRUC_C *id, int job, int *detail) {
    id->job = job;
    zmumps_c(id);
    *detail = id->infog[1];
    return id->infog[0];
}

int cpu_schur_analyze(ZMUMPS_STRUC_C *id, int n, int64_t nnz,
                      int *row, int *col, int size, int *contacts, int *detail) {
    id->par = 1;
    id->sym = 0;  // Complex Hermitian hopping need not be transpose-symmetric.
    id->comm_fortran = -987654;  // USE_COMM_WORLD with libmpiseq
    int status = run(id, -1, detail);
    if (status < 0) return status;

    id->icntl[0] = id->icntl[1] = id->icntl[2] = -1;
    id->icntl[3] = 0;
    id->icntl[5] = 0;   // No matching or scaling for a partial factorization
    id->icntl[6] = 5;   // METIS
    id->icntl[7] = 0;
    id->icntl[18] = 3;  // Full column-major Schur, one working process
    id->icntl[30] = 1;  // Discard factors as we go
    id->cntl[0] = 0.01;
    id->n = n;
    id->nnz = nnz;
    id->irn = row;
    id->jcn = col;
    id->size_schur = size;
    id->listvar_schur = contacts;
    id->nprow = id->npcol = 1;
    id->mblock = id->nblock = 100;

    status = run(id, 1, detail);
    if (status < 0) {
        int ignored;
        run(id, -2, &ignored);
    }
    return status;
}

int cpu_schur_factor(ZMUMPS_STRUC_C *id, ZMUMPS_COMPLEX *values,
                     ZMUMPS_COMPLEX *out, int *detail) {
    id->a = values;
    id->schur = out;
    id->schur_lld = id->size_schur;
    int status = run(id, 2, detail);
    id->a = id->schur = 0;
    // Schur mode can silently perturb singular interior pivots (INFOG(25)).
    if (status >= 0 && id->infog[24] > 0) {
        *detail = id->infog[24];
        return 1;
    }
    return status < 0 ? status : 0;
}

int cpu_schur_close(ZMUMPS_STRUC_C *id, int *detail) {
    return run(id, -2, detail);
}
