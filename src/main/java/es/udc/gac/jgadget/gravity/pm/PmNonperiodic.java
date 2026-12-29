// SPDX-License-Identifier: GPL-3.0-or-later
// Derived from Gadget-2 (pm_nonperiodic.c: pm_init_nonperiodic, pm_init_nonperiodic_allocate, pm_setup_nonperiodic_kernel, pmforce_nonperiodic), (c) 2005 Volker Springel.
package es.udc.gac.jgadget.gravity.pm;

import es.udc.gac.jgadget.comm.Communicator;
import es.udc.gac.jgadget.comm.RankLocalException;
import es.udc.gac.jgadget.comm.ReduceOp;
import es.udc.gac.jgadget.fft.Direction;
import es.udc.gac.jgadget.fft.LocalSizes;
import es.udc.gac.jgadget.fft.Rfftw3dMpi;
import es.udc.gac.jgadget.particles.Particles;
import java.util.Arrays;

/**
 * Non-periodic (isolated) PM solver of pm_nonperiodic.c, with {@code PLACEHIGHRESREGION} off (only
 * the coarse mesh, {@code kernel[0]}). This part holds the setup: the forward and inverse FFT plans
 * of the zero-padded mesh {@code GRID = 2 * PMGRID}, the slab tables of {@code pm_init_nonperiodic}
 * and the Green's function kernel of {@code pm_setup_nonperiodic_kernel}, transformed and
 * deconvolved twice with the CIC kernel; {@link #force} computes the long-range forces
 * ({@code pmforce_nonperiodic}).
 *
 * <p>The kernel spectrum is kept in the transposed order of {@code rfftwnd_mpi} with
 * {@code FFTW_TRANSPOSED_ORDER}: the coefficient {@code (y, x, z)}, with {@code y} in the local y
 * slab and {@code 0 <= z <= GRID/2}, is the complex number at index
 * {@code GRID * (GRID/2 + 1) * (y - slabstart_y) + (GRID/2 + 1) * x + z} (the {@code ip} of the C
 * source), stored as interleaved (re, im) doubles. This is the output layout of
 * {@link Rfftw3dMpi}.
 */
public final class PmNonperiodic {

    /** Message tag of the density-field exchange ({@code TAG_NONPERIOD_A} in Gadget-2). */
    static final int TAG_NONPERIOD_A = 29;

    /** Message tag of the force-field exchange ({@code TAG_NONPERIOD_B} in Gadget-2). */
    static final int TAG_NONPERIOD_B = 30;

    private final Communicator comm;
    /** Smallest {@code p} with {@code size <= 2^p} ({@code PTask}). */
    private final int pTask;
    private final int grid;
    private final Rfftw3dMpi fftForwardPlan;
    private final Rfftw3dMpi fftInversePlan;
    private final int slabstartX;
    private final int nslabX;
    private final int slabstartY;
    private final int nslabY;
    private final int fftsize;
    private final int maxfftsize;
    private final int[] slabToTask;
    private final int[] slabsPerTask;
    private final int[] firstSlabOfTask;
    /** Fourier transform of the Green's function ({@code kernel[0]} / {@code fft_of_kernel[0]}). */
    private final double[] kernel;
    /** Density, then potential, on the local x slab ({@code rhogrid}); allocated on the first {@link #force}. */
    private double[] rhogrid;
    /** {@code forcegrid}: exchange buffer and force field of the local patch; grown when needed. */
    private double[] forcegrid;
    /** {@code workspace}: CIC patch, FFT scratch and potential patch; grown when needed. */
    private double[] workspace;

    private PmNonperiodic(Communicator c, int pmGrid, boolean deconvolve) {
        if (pmGrid < 1 || (pmGrid & (pmGrid - 1)) != 0) {
            throw new IllegalArgumentException("pmGrid must be a power of two: " + pmGrid);
        }
        this.grid = 2 * pmGrid;
        this.comm = c;
        int ntask = c.size();
        int pt = 0;
        while (ntask > (1 << pt)) {
            pt++;
        }
        this.pTask = pt;

        // pm_init_nonperiodic: set up the FFTW plans.
        fftForwardPlan = Rfftw3dMpi.createPlan(c, grid, grid, grid, Direction.REAL_TO_COMPLEX);
        fftInversePlan = Rfftw3dMpi.createPlan(c, grid, grid, grid, Direction.COMPLEX_TO_REAL);

        // Work out the ranges on each processor.
        LocalSizes ls = fftForwardPlan.localSizes();
        nslabX = ls.localNx();
        slabstartX = ls.localXStart();
        nslabY = ls.localNyAfterTranspose();
        slabstartY = ls.localYStartAfterTranspose();
        fftsize = ls.totalLocalSize();

        int[] slabToTaskLocal = new int[grid];
        for (int i = 0; i < nslabX; i++) {
            slabToTaskLocal[slabstartX + i] = c.rank();
        }
        slabToTask = new int[grid];
        c.allreduce(slabToTaskLocal, slabToTask, grid, ReduceOp.SUM);

        slabsPerTask = new int[ntask];
        c.allgather(new int[] {nslabX}, 1, slabsPerTask);

        firstSlabOfTask = new int[ntask];
        c.allgather(new int[] {slabstartX}, 1, firstSlabOfTask);

        int[] max = new int[1];
        c.allreduce(new int[] {fftsize}, max, 1, ReduceOp.MAX);
        maxfftsize = max[0];

        // pm_setup_nonperiodic_kernel: the kernel in real space, then its forward transform.
        kernel = new double[fftsize];
        fillKernel(kernel, grid, slabstartX, nslabX);
        fftForwardPlan.transform(kernel, new double[fftsize]);

        if (deconvolve) {
            deconvolve();
        }
    }

    /**
     * Creates the solver setup. Collective: every rank of {@code c} calls it with the same
     * {@code pmGrid}.
     *
     * @param c communicator of all ranks
     * @param pmGrid {@code PMGRID}, a power of two; the FFT mesh is {@code 2 * pmGrid} per dimension
     * @return the setup, with the transformed and deconvolved kernel
     */
    public static PmNonperiodic create(Communicator c, int pmGrid) {
        return create(c, pmGrid, true);
    }

    /** As {@link #create(Communicator, int)}; {@code deconvolve = false} skips the CIC deconvolution (tests only). */
    static PmNonperiodic create(Communicator c, int pmGrid, boolean deconvolve) {
        return new PmNonperiodic(c, pmGrid, deconvolve);
    }

    /**
     * Computes the long-range non-periodic forces with the PM method ({@code pmforce_nonperiodic}
     * with {@code grnr = 0}) and <em>adds</em> them to {@code p.gravPM()}: CIC assignment of the
     * masses on the local patch, exchange of the patches onto the x slabs of the FFT mesh, product
     * with the kernel spectrum in Fourier space, exchange of the potential back onto the local
     * patches (with a buffer for the differencing), 4-point finite differences and CIC interpolation to the
     * particles. Collective: every rank calls it, including those without particles or slabs.
     *
     * <p>{@code region} must be placed for the mesh of this solver ({@code region.grid() == grid()}):
     * with another mesh size the local patch indices would not match the FFT mesh, so the call is
     * refused up front (C has no such check, its one mesh size is a global).
     *
     * @param region placement of the mesh ({@code All.Xmintot[0]}, {@code All.Corner[0]}, ...)
     * @param p      local particles: {@code pos()} and {@code mass()} are read, {@code gravPM()} is added to
     * @param g      gravitational constant {@code All.G}
     * @return {@code 0} on success; {@code 1} on every rank, without touching {@code gravPM}, when
     *     a particle of any rank lies outside {@code [xmintot, xmaxtot]}
     * @throws IllegalArgumentException if {@code region.grid() != grid()} (thrown before any
     *     communication, so only the ranks that pass a wrong region throw)
     * @throws RankLocalException with {@code 131231} or {@code 131288} in the message when the local
     *     patch leaves the mesh cells {@code [2, GRID/2 - 3]} (C {@code endrun}); the other ranks may
     *     stay blocked, so the run must abort
     */
    public int force(PmRegion region, Particles p, double g) {
        if (region.grid() != grid) {
            throw new IllegalArgumentException("PM region placed for GRID = " + region.grid()
                    + " but the solver mesh is GRID = " + grid);
        }
        return forceUnchecked(region, p, g);
    }

    /**
     * {@link #force} without the {@code region.grid() == grid()} check. Tests only: it is the way to
     * reach the C {@code endrun} codes 131231 and 131288, which no region placed for this mesh can trigger.
     */
    int forceUnchecked(PmRegion region, Particles p, double g) {
        final int ntask = comm.size();
        final int thisTask = comm.rank();
        final int grid2 = 2 * (grid / 2 + 1);
        final double totalMeshSize = region.totalMeshSize();
        final double[] xmintot = region.xmintot();
        final double[] xmaxtot = region.xmaxtot();
        final double[] corner = region.corner();
        final double[] upperCorner = region.upperCorner();
        final double[] pos = p.pos();
        final double[] mass = p.mass();
        final double[] gravPM = p.gravPM();
        final int numPart = p.count();

        double fac = g / StrictMath.pow(totalMeshSize, 4) * StrictMath.pow(totalMeshSize / grid, 3); /* to get potential */
        fac *= 1 / (2 * totalMeshSize / grid); /* for finite differencing */

        double toSlabFac = grid / totalMeshSize;

        /* first, establish the extension of the local patch in GRID (for binning) */
        int[] meshmin = new int[3];
        int[] meshmax = new int[3];
        for (int j = 0; j < 3; j++) {
            meshmin[j] = grid;
            meshmax[j] = 0;
        }

        int flag = 0;
        for (int i = 0; i < numPart; i++) {
            for (int j = 0; j < 3; j++) {
                if (pos[3 * i + j] < xmintot[j] || pos[3 * i + j] > xmaxtot[j]) {
                    flag++;
                    break;
                }
            }

            if (flag > 0) {
                continue;
            }

            if (pos[3 * i] >= corner[0] && pos[3 * i] < upperCorner[0]
                    && pos[3 * i + 1] >= corner[1] && pos[3 * i + 1] < upperCorner[1]
                    && pos[3 * i + 2] >= corner[2] && pos[3 * i + 2] < upperCorner[2]) {
                for (int j = 0; j < 3; j++) {
                    int slab = (int) (toSlabFac * (pos[3 * i + j] - corner[j]));

                    if (slab < meshmin[j]) {
                        meshmin[j] = slab;
                    }

                    if (slab > meshmax[j]) {
                        meshmax[j] = slab;
                    }
                }
            }
        }

        int[] flagsum = new int[1];
        comm.allreduce(new int[] {flag}, flagsum, 1, ReduceOp.SUM);
        if (flagsum[0] > 0) {
            return 1; /* error - need to return because particle were outside allowed range */
        }

        int[] meshminList = new int[3 * ntask];
        int[] meshmaxList = new int[3 * ntask];
        comm.allgather(meshmin, 3, meshminList);
        comm.allgather(meshmax, 3, meshmaxList);

        int dimx = meshmax[0] - meshmin[0] + 2;
        int dimy = meshmax[1] - meshmin[1] + 2;
        int dimz = meshmax[2] - meshmin[2] + 2;

        allocate(dimx + 4, dimy + 4, dimz + 4);

        // A rank without particles has negative dimensions: the loop bound is then negative and
        // nothing is cleared, as in C.
        for (int i = 0; i < dimx * dimy * dimz; i++) {
            workspace[i] = 0;
        }

        for (int i = 0; i < numPart; i++) {
            if (pos[3 * i] < corner[0] || pos[3 * i] >= upperCorner[0]) {
                continue;
            }
            if (pos[3 * i + 1] < corner[1] || pos[3 * i + 1] >= upperCorner[1]) {
                continue;
            }
            if (pos[3 * i + 2] < corner[2] || pos[3 * i + 2] >= upperCorner[2]) {
                continue;
            }

            int slabX = (int) (toSlabFac * (pos[3 * i] - corner[0]));
            double dx = toSlabFac * (pos[3 * i] - corner[0]) - slabX;
            slabX -= meshmin[0];
            int slabXX = slabX + 1;

            int slabY = (int) (toSlabFac * (pos[3 * i + 1] - corner[1]));
            double dy = toSlabFac * (pos[3 * i + 1] - corner[1]) - slabY;
            slabY -= meshmin[1];
            int slabYY = slabY + 1;

            int slabZ = (int) (toSlabFac * (pos[3 * i + 2] - corner[2]));
            double dz = toSlabFac * (pos[3 * i + 2] - corner[2]) - slabZ;
            slabZ -= meshmin[2];
            int slabZZ = slabZ + 1;

            double m = mass[i];
            workspace[(slabX * dimy + slabY) * dimz + slabZ] += m * (1.0 - dx) * (1.0 - dy) * (1.0 - dz);
            workspace[(slabX * dimy + slabYY) * dimz + slabZ] += m * (1.0 - dx) * dy * (1.0 - dz);
            workspace[(slabX * dimy + slabY) * dimz + slabZZ] += m * (1.0 - dx) * (1.0 - dy) * dz;
            workspace[(slabX * dimy + slabYY) * dimz + slabZZ] += m * (1.0 - dx) * dy * dz;

            workspace[(slabXX * dimy + slabY) * dimz + slabZ] += m * (dx) * (1.0 - dy) * (1.0 - dz);
            workspace[(slabXX * dimy + slabYY) * dimz + slabZ] += m * (dx) * dy * (1.0 - dz);
            workspace[(slabXX * dimy + slabY) * dimz + slabZZ] += m * (dx) * (1.0 - dy) * dz;
            workspace[(slabXX * dimy + slabYY) * dimz + slabZZ] += m * (dx) * dy * dz;
        }

        for (int i = 0; i < fftsize; i++) { /* clear local density field */
            rhogrid[i] = 0;
        }

        exchangeDensity(thisTask, ntask, grid2, meshmin, meshmax, meshminList, meshmaxList, dimy, dimz);

        /* Do the FFT of the density field */
        fftForwardPlan.transform(rhogrid, workspace);

        /* multiply with the Fourier transform of the Green's function (kernel) */
        for (int y = 0; y < nslabY; y++) {
            for (int x = 0; x < grid; x++) {
                for (int z = 0; z < grid / 2 + 1; z++) {
                    int ip = grid * (grid / 2 + 1) * y + (grid / 2 + 1) * x + z;

                    double re = rhogrid[2 * ip] * kernel[2 * ip] - rhogrid[2 * ip + 1] * kernel[2 * ip + 1];

                    double im = rhogrid[2 * ip] * kernel[2 * ip + 1] + rhogrid[2 * ip + 1] * kernel[2 * ip];

                    rhogrid[2 * ip] = re;
                    rhogrid[2 * ip + 1] = im;
                }
            }
        }

        /* get the potential by inverse FFT */
        fftInversePlan.transform(rhogrid, workspace);

        /* Now rhogrid holds the potential */
        /* construct the potential for the local patch */

        for (int j = 0; j < 3; j++) {
            if (meshmin[j] < 2) {
                throw new RankLocalException("endrun(131231): rank " + thisTask + ": the local PM patch starts at cell "
                        + meshmin[j] + " < 2 along dimension " + j);
            }
            if (meshmax[j] > grid / 2 - 3) {
                throw new RankLocalException("endrun(131288): rank " + thisTask + ": the local PM patch ends at cell "
                        + meshmax[j] + " > " + (grid / 2 - 3) + " along dimension " + j);
            }
        }

        exchangePotential(thisTask, ntask, grid2, meshmin, meshmax, meshminList, meshmaxList);

        differenceAndReadOut(pos, gravPM, numPart, meshmin, meshmax, corner, toSlabFac, fac);

        return 0;
    }

    /**
     * {@code pm_init_nonperiodic_allocate}: the largest patch over all ranks (an {@code Allreduce} on
     * every call), then {@code rhogrid}, {@code forcegrid} and {@code workspace} are allocated on the
     * first call and grown when a later patch needs more room. The arguments are the dimensions of the
     * local patch with its buffer; on a rank without particles they are negative and count as zero.
     */
    private void allocate(int dx, int dy, int dz) {
        // C multiplies in int; the product is taken in long and an empty patch counts as zero, so
        // that the negative dimensions of a rank without particles cannot overflow.
        long dimprod = Math.max(0L, (long) dx * dy * dz);
        long[] max = new long[1];
        comm.allreduce(new long[] {dimprod}, max, 1, ReduceOp.MAX);
        int dimprodmax = Math.toIntExact(max[0]);

        if (rhogrid == null) {
            rhogrid = new double[fftsize];
        }
        int forceSize = Math.max(fftsize, dimprodmax);
        if (forcegrid == null || forcegrid.length < forceSize) {
            forcegrid = new double[forceSize];
        }
        int workSize = Math.max(maxfftsize, dimprodmax);
        if (workspace == null || workspace.length < workSize) {
            workspace = new double[workSize];
        }
    }

    /**
     * The first exchange of {@code pmforce_nonperiodic}: every rank sends the slabs of its CIC patch
     * ({@code workspace}) to the ranks that own them, which add them to {@code rhogrid}. Pairs of ranks
     * meet at {@code level = rank ^ peer}; a pair with nothing to exchange in either direction skips the
     * level, and both sides of a pair take the same decision.
     */
    private void exchangeDensity(int thisTask, int ntask, int grid2, int[] meshmin, int[] meshmax,
            int[] meshminList, int[] meshmaxList, int dimy, int dimz) {
        for (int level = 0; level < (1 << pTask); level++) { /* note: for level=0, target is the same task */
            int sendTask = thisTask;
            int recvTask = thisTask ^ level;
            if (recvTask < ntask) {
                /* check how much we have to send */
                int sendmin = 2 * grid;
                int sendmax = -1;
                for (int slabX = meshmin[0]; slabX < meshmax[0] + 2; slabX++) {
                    if (slabToTask[slabX] == recvTask) {
                        if (slabX < sendmin) {
                            sendmin = slabX;
                        }
                        if (slabX > sendmax) {
                            sendmax = slabX;
                        }
                    }
                }
                if (sendmax == -1) {
                    sendmin = 0;
                }

                /* check how much we have to receive */
                int recvmin = 2 * grid;
                int recvmax = -1;
                for (int slabX = meshminList[3 * recvTask]; slabX < meshmaxList[3 * recvTask] + 2; slabX++) {
                    if (slabToTask[slabX] == sendTask) {
                        if (slabX < recvmin) {
                            recvmin = slabX;
                        }
                        if (slabX > recvmax) {
                            recvmax = slabX;
                        }
                    }
                }
                if (recvmax == -1) {
                    recvmin = 0;
                }

                if ((recvmax - recvmin) >= 0 || (sendmax - sendmin) >= 0) { /* ok, we have a contribution to the slab */
                    int recvDimy = meshmaxList[3 * recvTask + 1] - meshminList[3 * recvTask + 1] + 2;
                    int recvDimz = meshmaxList[3 * recvTask + 2] - meshminList[3 * recvTask + 2] + 2;

                    int sendCount = (sendmax - sendmin + 1) * dimy * dimz;
                    // C passes the pointer even when nothing is sent; Java rejects a negative offset.
                    int sendOff = sendCount > 0 ? (sendmin - meshmin[0]) * dimy * dimz : 0;
                    if (level > 0) {
                        int recvCount = (recvmax - recvmin + 1) * recvDimy * recvDimz;
                        comm.sendrecv(workspace, sendOff, sendCount, recvTask, TAG_NONPERIOD_A,
                                forcegrid, 0, recvCount, recvTask, TAG_NONPERIOD_A);
                    } else if (sendCount > 0) {
                        System.arraycopy(workspace, sendOff, forcegrid, 0, sendCount);
                    }

                    for (int slabX = recvmin; slabX <= recvmax; slabX++) {
                        int slabXX = slabX - firstSlabOfTask[thisTask];

                        if (slabXX >= 0 && slabXX < slabsPerTask[thisTask]) {
                            for (int slabY = meshminList[3 * recvTask + 1];
                                    slabY <= meshmaxList[3 * recvTask + 1] + 1; slabY++) {
                                int slabYY = slabY;

                                for (int slabZ = meshminList[3 * recvTask + 2];
                                        slabZ <= meshmaxList[3 * recvTask + 2] + 1; slabZ++) {
                                    int slabZZ = slabZ;

                                    rhogrid[grid * grid2 * slabXX + grid2 * slabYY + slabZZ] +=
                                            forcegrid[((slabX - recvmin) * recvDimy
                                                    + (slabY - meshminList[3 * recvTask + 1])) * recvDimz
                                                    + (slabZ - meshminList[3 * recvTask + 2])];
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    /**
     * The second exchange of {@code pmforce_nonperiodic}: every rank sends the potential of its slabs
     * ({@code rhogrid}) that fall inside the patch of a peer, extended by two cells below and three
     * above, and receives into {@code workspace} the potential of its own extended patch.
     */
    private void exchangePotential(int thisTask, int ntask, int grid2, int[] meshmin, int[] meshmax,
            int[] meshminList, int[] meshmaxList) {
        int dimy = meshmax[1] - meshmin[1] + 6;
        int dimz = meshmax[2] - meshmin[2] + 6;

        for (int level = 0; level < (1 << pTask); level++) { /* note: for level=0, target is the same task */
            int sendTask = thisTask;
            int recvTask = thisTask ^ level;

            if (recvTask < ntask) {
                /* check how much we have to send */
                int sendmin = 2 * grid;
                int sendmax = -grid;
                for (int slabX = meshminList[3 * recvTask] - 2; slabX < meshmaxList[3 * recvTask] + 4; slabX++) {
                    if (slabToTask[slabX] == sendTask) {
                        if (slabX < sendmin) {
                            sendmin = slabX;
                        }
                        if (slabX > sendmax) {
                            sendmax = slabX;
                        }
                    }
                }
                if (sendmax == -grid) {
                    sendmin = sendmax + 1;
                }

                /* check how much we have to receive */
                int recvmin = 2 * grid;
                int recvmax = -grid;
                for (int slabX = meshmin[0] - 2; slabX < meshmax[0] + 4; slabX++) {
                    if (slabToTask[slabX] == recvTask) {
                        if (slabX < recvmin) {
                            recvmin = slabX;
                        }
                        if (slabX > recvmax) {
                            recvmax = slabX;
                        }
                    }
                }
                if (recvmax == -grid) {
                    recvmin = recvmax + 1;
                }

                if ((recvmax - recvmin) >= 0 || (sendmax - sendmin) >= 0) { /* ok, we have a contribution to the slab */
                    int recvDimy = meshmaxList[3 * recvTask + 1] - meshminList[3 * recvTask + 1] + 6;
                    int recvDimz = meshmaxList[3 * recvTask + 2] - meshminList[3 * recvTask + 2] + 6;

                    /* prepare what we want to send */
                    if (sendmax - sendmin >= 0) {
                        for (int slabX = sendmin; slabX <= sendmax; slabX++) {
                            int slabXX = slabX - firstSlabOfTask[thisTask];

                            for (int slabY = meshminList[3 * recvTask + 1] - 2;
                                    slabY < meshmaxList[3 * recvTask + 1] + 4; slabY++) {
                                int slabYY = slabY;

                                for (int slabZ = meshminList[3 * recvTask + 2] - 2;
                                        slabZ < meshmaxList[3 * recvTask + 2] + 4; slabZ++) {
                                    int slabZZ = slabZ;

                                    forcegrid[((slabX - sendmin) * recvDimy
                                            + (slabY - (meshminList[3 * recvTask + 1] - 2))) * recvDimz
                                            + slabZ - (meshminList[3 * recvTask + 2] - 2)] =
                                            rhogrid[grid * grid2 * slabXX + grid2 * slabYY + slabZZ];
                                }
                            }
                        }
                    }

                    int recvCount = (recvmax - recvmin + 1) * dimy * dimz;
                    // C passes the pointer even when nothing is received; Java rejects a negative offset.
                    int recvOff = recvCount > 0 ? (recvmin - (meshmin[0] - 2)) * dimy * dimz : 0;
                    if (level > 0) {
                        int sendCount = (sendmax - sendmin + 1) * recvDimy * recvDimz;
                        comm.sendrecv(forcegrid, 0, sendCount, recvTask, TAG_NONPERIOD_B,
                                workspace, recvOff, recvCount, recvTask, TAG_NONPERIOD_B);
                    } else if (recvCount > 0) {
                        System.arraycopy(forcegrid, 0, workspace, recvOff, recvCount);
                    }
                }
            }
        }
    }

    /**
     * The last part of {@code pmforce_nonperiodic}: for each dimension, the force field of the local
     * patch by 4-point finite differences of the potential in {@code workspace}, then its CIC
     * interpolation added to {@code gravPM}.
     */
    private void differenceAndReadOut(double[] pos, double[] gravPM, int numPart, int[] meshmin, int[] meshmax,
            double[] corner, double toSlabFac, double fac) {
        int dimy = meshmax[1] - meshmin[1] + 2;
        int dimz = meshmax[2] - meshmin[2] + 2;

        int potDimy = meshmax[1] - meshmin[1] + 6;
        int potDimz = meshmax[2] - meshmin[2] + 6;

        for (int dim = 0; dim < 3; dim++) { /* Calculate each component of the force. */
            /* get the force component by finite differencing the potential */
            /* note: "workspace" now contains the potential for the local patch, plus a suffiently large buffer region */

            for (int x = 0; x < meshmax[0] - meshmin[0] + 2; x++) {
                for (int y = 0; y < meshmax[1] - meshmin[1] + 2; y++) {
                    for (int z = 0; z < meshmax[2] - meshmin[2] + 2; z++) {
                        int xl = x;
                        int xr = x;
                        int xll = x;
                        int xrr = x;
                        int yl = y;
                        int yr = y;
                        int yll = y;
                        int yrr = y;
                        int zl = z;
                        int zr = z;
                        int zll = z;
                        int zrr = z;

                        switch (dim) {
                            case 0:
                                xr = x + 1;
                                xrr = x + 2;
                                xl = x - 1;
                                xll = x - 2;
                                break;
                            case 1:
                                yr = y + 1;
                                yl = y - 1;
                                yrr = y + 2;
                                yll = y - 2;
                                break;
                            default:
                                zr = z + 1;
                                zl = z - 1;
                                zrr = z + 2;
                                zll = z - 2;
                                break;
                        }

                        forcegrid[(x * dimy + y) * dimz + z] =
                                fac * ((4.0 / 3)
                                        * (workspace[((xl + 2) * potDimy + (yl + 2)) * potDimz + (zl + 2)]
                                                - workspace[((xr + 2) * potDimy + (yr + 2)) * potDimz + (zr + 2)])
                                        - (1.0 / 6)
                                        * (workspace[((xll + 2) * potDimy + (yll + 2)) * potDimz + (zll + 2)]
                                                - workspace[((xrr + 2) * potDimy + (yrr + 2)) * potDimz + (zrr + 2)]));
                    }
                }
            }

            /* read out the forces */
            for (int i = 0; i < numPart; i++) {
                int slabX = (int) (toSlabFac * (pos[3 * i] - corner[0]));
                double dx = toSlabFac * (pos[3 * i] - corner[0]) - slabX;
                slabX -= meshmin[0];
                int slabXX = slabX + 1;

                int slabY = (int) (toSlabFac * (pos[3 * i + 1] - corner[1]));
                double dy = toSlabFac * (pos[3 * i + 1] - corner[1]) - slabY;
                slabY -= meshmin[1];
                int slabYY = slabY + 1;

                int slabZ = (int) (toSlabFac * (pos[3 * i + 2] - corner[2]));
                double dz = toSlabFac * (pos[3 * i + 2] - corner[2]) - slabZ;
                slabZ -= meshmin[2];
                int slabZZ = slabZ + 1;

                double accDim = forcegrid[(slabX * dimy + slabY) * dimz + slabZ] * (1.0 - dx) * (1.0 - dy) * (1.0 - dz);
                accDim += forcegrid[(slabX * dimy + slabYY) * dimz + slabZ] * (1.0 - dx) * dy * (1.0 - dz);
                accDim += forcegrid[(slabX * dimy + slabY) * dimz + slabZZ] * (1.0 - dx) * (1.0 - dy) * dz;
                accDim += forcegrid[(slabX * dimy + slabYY) * dimz + slabZZ] * (1.0 - dx) * dy * dz;

                accDim += forcegrid[(slabXX * dimy + slabY) * dimz + slabZ] * (dx) * (1.0 - dy) * (1.0 - dz);
                accDim += forcegrid[(slabXX * dimy + slabYY) * dimz + slabZ] * (dx) * dy * (1.0 - dz);
                accDim += forcegrid[(slabXX * dimy + slabY) * dimz + slabZZ] * (dx) * (1.0 - dy) * dz;
                accDim += forcegrid[(slabXX * dimy + slabYY) * dimz + slabZZ] * (dx) * dy * dz;

                gravPM[3 * i + dim] += accDim;
            }
        }
    }

    /**
     * Writes the real-space Green's function of the long-range potential on the x slab
     * {@code [slabStartX, slabStartX + nSlabX)} of a {@code grid^3} mesh, at
     * {@code kernel[grid * GRID2 * (i - slabStartX) + GRID2 * j + k]} with
     * {@code GRID2 = 2 * (grid/2 + 1)}. Only positions {@code k < grid} are written; the caller
     * clears the array first (as {@code pm_setup_nonperiodic_kernel} does).
     */
    static void fillKernel(double[] kernel, int grid, int slabStartX, int nSlabX) {
        int grid2 = 2 * (grid / 2 + 1);
        for (int i = slabStartX; i < (slabStartX + nSlabX); i++) {
            for (int j = 0; j < grid; j++) {
                for (int k = 0; k < grid; k++) {
                    double x = ((double) i) / grid;
                    double y = ((double) j) / grid;
                    double z = ((double) k) / grid;

                    if (x >= 0.5) {
                        x -= 1.0;
                    }
                    if (y >= 0.5) {
                        y -= 1.0;
                    }
                    if (z >= 0.5) {
                        z -= 1.0;
                    }

                    double r = Math.sqrt(x * x + y * y + z * z);

                    double u = 0.5 * r / (PmRegion.ASMTH / grid);

                    double fac = 1 - Erfc.erfc(u);

                    if (r > 0) {
                        kernel[grid * grid2 * (i - slabStartX) + grid2 * j + k] = -fac / r;
                    } else {
                        kernel[grid * grid2 * (i - slabStartX) + grid2 * j + k] =
                                -1 / (Math.sqrt(Math.PI) * (PmRegion.ASMTH / grid));
                    }
                }
            }
        }
    }

    /** Deconvolves the Green's function twice with the CIC kernel, over the local transposed slab. */
    private void deconvolve() {
        for (int y = slabstartY; y < slabstartY + nslabY; y++) {
            for (int x = 0; x < grid; x++) {
                for (int z = 0; z < grid / 2 + 1; z++) {
                    double kx;
                    double ky;
                    double kz;
                    if (x > grid / 2) {
                        kx = x - grid;
                    } else {
                        kx = x;
                    }
                    if (y > grid / 2) {
                        ky = y - grid;
                    } else {
                        ky = y;
                    }
                    if (z > grid / 2) {
                        kz = z - grid;
                    } else {
                        kz = z;
                    }

                    double k2 = kx * kx + ky * ky + kz * kz;

                    if (k2 > 0) {
                        double fx = 1;
                        double fy = 1;
                        double fz = 1;
                        if (kx != 0) {
                            fx = (Math.PI * kx) / grid;
                            fx = StrictMath.sin(fx) / fx;
                        }
                        if (ky != 0) {
                            fy = (Math.PI * ky) / grid;
                            fy = StrictMath.sin(fy) / fy;
                        }
                        if (kz != 0) {
                            fz = (Math.PI * kz) / grid;
                            fz = StrictMath.sin(fz) / fz;
                        }
                        double ff = 1 / (fx * fy * fz);
                        ff = ff * ff * ff * ff;

                        int ip = grid * (grid / 2 + 1) * (y - slabstartY) + (grid / 2 + 1) * x + z;
                        kernel[2 * ip] *= ff;
                        kernel[2 * ip + 1] *= ff;
                    }
                }
            }
        }
    }

    /** FFT mesh size per dimension, {@code GRID = 2 * PMGRID}. */
    public int grid() {
        return grid;
    }

    /**
     * Copy of the local kernel spectrum: the {@code nslab_y * GRID * (GRID/2 + 1)} complex
     * coefficients of the local transposed y slab, as interleaved (re, im) doubles (see the class
     * comment for the order). Empty on a rank without a y slab.
     */
    double[] kernelSpectrum() {
        return Arrays.copyOf(kernel, 2 * nslabY * grid * (grid / 2 + 1));
    }

    /** Copy of {@code slab_to_task}: the rank owning each x slab. */
    int[] slabToTask() {
        return slabToTask.clone();
    }

    /** Copy of {@code slabs_per_task}: the number of x slabs of each rank. */
    int[] slabsPerTask() {
        return slabsPerTask.clone();
    }

    /** Copy of {@code first_slab_of_task}: the first x slab of each rank. */
    int[] firstSlabOfTask() {
        return firstSlabOfTask.clone();
    }
}
