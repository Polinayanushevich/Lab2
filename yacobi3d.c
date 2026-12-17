#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <mpi.h>

#define X0  -1.0
#define Y0  -1.0
#define Z0  -1.0
#define DX   2.0
#define DY   2.0
#define DZ   2.0
#define A_PARAM   1e5
#define EPSILON   1e-8
#define MAX_ITER  5000
#define NX 300
#define NY 300
#define NZ 300

int main(int argc, char** argv) {
    int rank, size;
    double hx, hy, hz;
    double cx, cy, cz, cc;
    int base, rem, local_nz, k_start;
    int nx1, ny1, nz_loc, total;
    double *phi, *phi_new, *tmp;
    int kl, kg, j, i, idx;
    double z, y, x, rho, d, exact;
    int rank_down, rank_up;
    int plane;
    MPI_Request reqs[4];
    MPI_Status  stats[4];
    double t_start, t_end;
    int iter;
    double max_diff, local_max;
    double max_err, global_err;

    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    hx = DX / NX;
    hy = DY / NY;
    hz = DZ / NZ;
    cx = 1.0 / (hx * hx);
    cy = 1.0 / (hy * hy);
    cz = 1.0 / (hz * hz);
    cc = 2.0*(cx+cy+cz) + A_PARAM;

    /* Распределение внутренних слоёв k = 1 .. NZ-1 между процессами */
    base = (NZ - 1) / size;
    rem  = (NZ - 1) % size;
    if (rank < rem) {
        local_nz = base + 1;
        k_start  = rank * local_nz + 1;
    } else {
        local_nz = base;
        k_start  = rem*(base+1) + (rank-rem)*base + 1;
    }

    nx1 = NX + 1;
    ny1 = NY + 1;
    nz_loc = local_nz + 2;   /* +2 гало-слоя */
    total = nx1 * ny1 * nz_loc;

    phi     = (double*)calloc((size_t)total, sizeof(double));
    phi_new = (double*)calloc((size_t)total, sizeof(double));
    if (!phi || !phi_new) {
        fprintf(stderr, "Rank %d: allocation failed (total=%d)\n", rank, total);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    /* Инициализация: граничные условия пишем одинаково в оба массива */
    for (kl = 0; kl < nz_loc; kl++) {
        if (kl == 0)            kg = k_start - 1;
        else if (kl == nz_loc-1) kg = k_start + local_nz;
        else                    kg = k_start + kl - 1;
        z = Z0 + kg * hz;
        for (j = 0; j < ny1; j++) {
            y = Y0 + j * hy;
            for (i = 0; i < nx1; i++) {
                x = X0 + i * hx;
                idx = kl*nx1*ny1 + j*nx1 + i;
                if (kg==0 || kg==NZ || j==0 || j==NY || i==0 || i==NX) {
                    phi[idx]     = x*x + y*y + z*z;
                    phi_new[idx] = x*x + y*y + z*z;
                } else {
                    phi[idx]     = 0.0;
                    phi_new[idx] = 0.0;
                }
            }
        }
    }

    rank_down = (rank > 0)        ? rank-1     : MPI_PROC_NULL;
    rank_up   = (rank < size-1)   ? rank+1     : MPI_PROC_NULL;
    plane = nx1 * ny1;

    t_start = MPI_Wtime();

    iter = 0;
    max_diff = 1.0;

    while (max_diff > EPSILON && iter < MAX_ITER) {
        int nreq = 0;

        /* --- Асинхронный обмен гало-слоями --- */
        if (rank_down != MPI_PROC_NULL)
            MPI_Irecv(phi + 0, plane, MPI_DOUBLE,
                      rank_down, 0, MPI_COMM_WORLD, &reqs[nreq++]);
        if (rank_up != MPI_PROC_NULL)
            MPI_Irecv(phi + (local_nz+1)*plane, plane, MPI_DOUBLE,
                      rank_up, 1, MPI_COMM_WORLD, &reqs[nreq++]);
        if (rank_up != MPI_PROC_NULL)
            MPI_Isend(phi + local_nz*plane, plane, MPI_DOUBLE,
                      rank_up, 0, MPI_COMM_WORLD, &reqs[nreq++]);
        if (rank_down != MPI_PROC_NULL)
            MPI_Isend(phi + 1*plane, plane, MPI_DOUBLE,
                      rank_down, 1, MPI_COMM_WORLD, &reqs[nreq++]);


        if (nreq > 0) MPI_Waitall(nreq, reqs, stats);

        local_max = 0.0;

        if (local_nz > 0) {
            for (kl = 1; kl <= local_nz; kl++) {
                kg = k_start + kl - 1;
                z = Z0 + kg * hz;
                for (j = 1; j < ny1-1; j++) {
                    y = Y0 + j * hy;
                    for (i = 1; i < nx1-1; i++) {
                        x = X0 + i * hx;
                        idx = kl*nx1*ny1 + j*nx1 + i;
                        rho = 6.0 - A_PARAM*(x*x + y*y + z*z);
                        phi_new[idx] = (cx*(phi[idx-1]      + phi[idx+1])
                                      + cy*(phi[idx-nx1]    + phi[idx+nx1])
                                      + cz*(phi[idx-plane]  + phi[idx+plane])
                                      - rho) / cc;
                        d = fabs(phi_new[idx] - phi[idx]);
                        if (d > local_max) local_max = d;
                    }
                }
            }
        }

        MPI_Allreduce(&local_max, &max_diff, 1,
                      MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);

        tmp     = phi;
        phi     = phi_new;
        phi_new = tmp;

        iter++;
    }

    t_end = MPI_Wtime();
    if (rank == 0) {
        if (iter >= MAX_ITER)
            printf("Max iter exceeded\n");
        else
            printf("Converged: %d iter\n", iter);
        printf("Time: %.3f sec\n", t_end - t_start);
    }

    /* Погрешность по внутренним слоям */
    max_err = 0.0;
    if (local_nz > 0) {
        for (kl = 1; kl <= local_nz; kl++) {
            kg = k_start + kl - 1;
            z = Z0 + kg * hz;
            for (j = 0; j < ny1; j++) {
                y = Y0 + j * hy;
                for (i = 0; i < nx1; i++) {
                    x = X0 + i * hx;
                    exact = x*x + y*y + z*z;
                    idx = kl*nx1*ny1 + j*nx1 + i;
                    d = fabs(phi[idx] - exact);
                    if (d > max_err) max_err = d;
                }
            }
        }
    }
    MPI_Allreduce(&max_err, &global_err, 1,
                  MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);

    if (rank == 0)
        printf("Max error: %e\n", global_err);

    free(phi);
    free(phi_new);
    MPI_Finalize();
    return 0;
}
