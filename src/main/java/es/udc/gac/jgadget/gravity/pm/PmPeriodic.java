// SPDX-License-Identifier: GPL-3.0-or-later
// Derived from Gadget-2 (pm_periodic.c: pm_init_periodic, pm_init_periodic_allocate, pmforce_periodic), (c) 2005 Volker Springel.
package es.udc.gac.jgadget.gravity.pm;

import es.udc.gac.jgadget.comm.Communicator;
import es.udc.gac.jgadget.comm.RankLocalException;
import es.udc.gac.jgadget.comm.ReduceOp;
import es.udc.gac.jgadget.fft.Direction;
import es.udc.gac.jgadget.fft.LocalSizes;
import es.udc.gac.jgadget.fft.Rfftw3dMpi;
import es.udc.gac.jgadget.particles.Particles;

/**
 * Periodic PM solver of pm_periodic.c: a mesh of {@code PMGRID} cells per dimension that covers the
 * box {@code [0, BoxSize]}, with the Green's function applied directly in Fourier space.
 *
 * <p>Patch indices are not wrapped: the local patch goes from {@code meshmin} to
 * {@code meshmax + 1}, or from {@code meshmin - 2} to {@code meshmax + 3} with the buffer of the
 * finite differences, and an index is reduced modulo {@code PMGRID} only to find its slab or its cell
 * of the FFT mesh. So a rank may need the slabs of another one in two separate ranges, which are
 * exchanged one after the other.
 */
public final class PmPeriodic {

    /** Message tag of the density-field exchange ({@code TAG_PERIODIC_A} in Gadget-2). */
    static final int TAG_PERIODIC_A = 25;

    /** Message tag of the potential exchange ({@code TAG_PERIODIC_B} in Gadget-2). */
    static final int TAG_PERIODIC_B = 26;

    private final Communicator comm;
    /** Smallest {@code p} with {@code size <= 2^p} ({@code PTask}). */
    private final int pTask;
    /** {@code PMGRID}. */
    private final int grid;
    private final double boxSize;
    private final boolean deconvolve;
    private final double asmth;
    private final double toSlabFac;
    private final Rfftw3dMpi fftForwardPlan;
    private final Rfftw3dMpi fftInversePlan;
    private final int slabstartY;
    private final int nslabY;
    private final int fftsize;
    private final int maxfftsize;
    private final int[] slabToTask;
    private final int[] slabsPerTask;
    private final int[] firstSlabOfTask;
    /** {@link #sincTable} of the mesh. */
    private final double[] sinc;
    /** {@link #smoothingTable} of the mesh. */
    private final double[] smoothing;
    /** Density, then potential, on the local x slab ({@code rhogrid}); allocated on the first {@link #force}. */
    private double[] rhogrid;
    /** {@code forcegrid}: exchange buffer and force field of the local patch; grown when needed. */
    private double[] forcegrid;
    /** {@code workspace}: CIC patch, FFT scratch and potential patch; grown when needed. */
    private double[] workspace;

    private PmPeriodic(Communicator c, int pmGrid, double boxSize, boolean deconvolve) {
        // With 4 cells a rank can own three separate ranges of an extended patch, and the C code (and
        // exchangePotential) handles two; from 8 cells on there are never more than two.
        if (pmGrid < 8 || (pmGrid & (pmGrid - 1)) != 0) {
            throw new IllegalArgumentException("PMGRID must be a power of two of at least 8, got " + pmGrid);
        }
        if (!(boxSize > 0) || Double.isInfinite(boxSize)) {
            throw new IllegalArgumentException("BoxSize must be positive and finite, got " + boxSize);
        }
        this.comm = c;
        this.grid = pmGrid;
        this.boxSize = boxSize;
        this.deconvolve = deconvolve;
        this.asmth = PmRegion.ASMTH * boxSize / pmGrid;
        this.toSlabFac = pmGrid / boxSize;
        int ntask = c.size();
        int pt = 0;
        while (ntask > (1 << pt)) {
            pt++;
        }
        this.pTask = pt;

        /* Set up the FFTW plan files. */
        fftForwardPlan = Rfftw3dMpi.createPlan(c, grid, grid, grid, Direction.REAL_TO_COMPLEX);
        fftInversePlan = Rfftw3dMpi.createPlan(c, grid, grid, grid, Direction.COMPLEX_TO_REAL);

        /* Workspace out the ranges on each processor. */
        LocalSizes ls = fftForwardPlan.localSizes();
        int nslabX = ls.localNx();
        int slabstartX = ls.localXStart();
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

        double asmth2 = (2 * Math.PI) * asmth / boxSize;
        asmth2 *= asmth2;
        sinc = sincTable(grid);
        smoothing = smoothingTable(grid, asmth2);
    }

    /**
     * The factor {@code sin(x) / x}, {@code x = pi k / grid}, of the CIC deconvolution for each index of one dimension of the
     * mesh, whose wave number {@code k} is the index, or the index minus {@code grid} above {@code grid / 2}. C computes it
     * for every mode.
     */
    static double[] sincTable(int grid) {
        double[] table = new double[grid];
        table[0] = 1;
        for (int i = 1; i < grid; i++) {
            double k = i > grid / 2 ? i - grid : i;
            double f = (Math.PI * k) / grid;
            table[i] = StrictMath.sin(f) / f;
        }
        return table;
    }

    /** The Green's function {@code -exp(-k2 asmth2) / k2} for each square {@code k2} of a wave vector; 0 for {@code k2 = 0}. */
    static double[] smoothingTable(int grid, double asmth2) {
        double[] table = new double[3 * (grid / 2) * (grid / 2) + 1];
        for (int i = 1; i < table.length; i++) {
            double k2 = i;
            table[i] = -StrictMath.exp(-k2 * asmth2) / k2;
        }
        return table;
    }

    /**
     * Creates the solver setup ({@code pm_init_periodic}). Collective: every rank of {@code c} calls it
     * with the same arguments.
     *
     * @param c       communicator of all ranks
     * @param pmGrid  {@code PMGRID}, the mesh cells per dimension: a power of two, at least 8
     * @param boxSize {@code All.BoxSize}, positive
     * @return the solver
     * @throws IllegalArgumentException if {@code pmGrid} or {@code boxSize} is not valid
     */
    public static PmPeriodic create(Communicator c, int pmGrid, double boxSize) {
        return create(c, pmGrid, boxSize, true);
    }

    /** As the public one; {@code deconvolve = false} skips the CIC deconvolution (tests only). */
    static PmPeriodic create(Communicator c, int pmGrid, double boxSize, boolean deconvolve) {
        return new PmPeriodic(c, pmGrid, boxSize, deconvolve);
    }

    /** Scale of the short-range/long-range split, {@code All.Asmth[0]}. */
    public double asmth() {
        return asmth;
    }

    /** Cut-off radius of the short-range force, {@code All.Rcut[0]}. */
    public double rcut() {
        return PmRegion.RCUT * asmth;
    }

    /**
     * Computes the long-range periodic forces with the PM method ({@code pmforce_periodic}) and
     * <em>adds</em> them to {@code p.gravPM()} (C assigns them): CIC assignment of the masses on the local
     * patch, exchange of the patches onto the x slabs of the FFT mesh, product with the Green's function
     * in Fourier space, exchange of the potential back onto the local patches, 4-point finite differences
     * and CIC interpolation to the particles. Collective: every rank calls it, including those without
     * particles or slabs.
     *
     * @param p local particles, with positions in {@code [0, BoxSize]}: {@code pos()} and {@code mass()}
     *          are read, {@code gravPM()} is added to
     * @param g gravitational constant {@code All.G}
     * @throws RankLocalException if a local particle lies outside the box (C does not check it); the other
     *     ranks may stay blocked, so the run must abort
     */
    public void force(Particles p, double g) {
        final int ntask = comm.size();
        final int thisTask = comm.rank();
        final int grid2 = 2 * (grid / 2 + 1);
        final double[] pos = p.pos();
        final double[] mass = p.mass();
        final int numPart = p.count();

        double fac = g / (Math.PI * boxSize); /* to get potential */
        fac *= 1 / (2 * boxSize / grid); /* for finite differencing */

        /* first, establish the extension of the local patch in the PMGRID  */
        int[] meshmin = new int[3];
        int[] meshmax = new int[3];
        for (int j = 0; j < 3; j++) {
            meshmin[j] = grid;
            meshmax[j] = 0;
        }

        for (int i = 0; i < numPart; i++) {
            for (int j = 0; j < 3; j++) {
                double x = pos[3 * i + j];
                // Written so that NaN is rejected too.
                if (!(x >= 0 && x <= boxSize)) {
                    throw new RankLocalException("rank " + thisTask + ": particle " + i + " at (" + pos[3 * i] + ", "
                            + pos[3 * i + 1] + ", " + pos[3 * i + 2] + ") lies outside the periodic box [0, "
                            + boxSize + "]");
                }

                int slab = cell(x);

                if (slab < meshmin[j]) {
                    meshmin[j] = slab;
                }

                if (slab > meshmax[j]) {
                    meshmax[j] = slab;
                }
            }
        }

        int[] meshminList = new int[3 * ntask];
        int[] meshmaxList = new int[3 * ntask];
        comm.allgather(meshmin, 3, meshminList);
        comm.allgather(meshmax, 3, meshmaxList);

        int dimx = meshmax[0] - meshmin[0] + 2;
        int dimy = meshmax[1] - meshmin[1] + 2;
        int dimz = meshmax[2] - meshmin[2] + 2;

        allocate(dimx + 4, dimy + 4, dimz + 4);

        // A rank without particles has negative dimensions and nothing to clear.
        if (numPart > 0) {
            for (int i = 0; i < dimx * dimy * dimz; i++) {
                workspace[i] = 0;
            }
        }

        for (int i = 0; i < numPart; i++) {
            int slabX = cell(pos[3 * i]);
            double dx = toSlabFac * pos[3 * i] - slabX;
            slabX -= meshmin[0];
            int slabXX = slabX + 1;

            int slabY = cell(pos[3 * i + 1]);
            double dy = toSlabFac * pos[3 * i + 1] - slabY;
            slabY -= meshmin[1];
            int slabYY = slabY + 1;

            int slabZ = cell(pos[3 * i + 2]);
            double dz = toSlabFac * pos[3 * i + 2] - slabZ;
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

        /* multiply with Green's function for the potential */
        applyGreensFunction();

        /* Do the FFT to get the potential */
        fftInversePlan.transform(rhogrid, workspace);

        /* Now rhogrid holds the potential */
        /* construct the potential for the local patch */
        exchangePotential(thisTask, ntask, grid2, meshmin, meshmax, meshminList, meshmaxList);

        differenceAndReadOut(pos, p.gravPM(), numPart, meshmin, meshmax, fac);
    }

    /** Mesh cell of a coordinate; {@code x == BoxSize} belongs to the last cell. */
    private int cell(double x) {
        int slab = (int) (toSlabFac * x);
        if (slab >= grid) {
            slab = grid - 1;
        }
        return slab;
    }

    /**
     * {@code pm_init_periodic_allocate}: the largest patch over all ranks (an {@code Allreduce} on every
     * call), then {@code rhogrid}, {@code forcegrid} and {@code workspace} are allocated on the first call
     * and grown when a later patch needs more room. The arguments are the dimensions of the local patch
     * with its buffer; on a rank without particles they are negative and count as zero.
     */
    private void allocate(int dx, int dy, int dz) {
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
     * The first exchange of {@code pmforce_periodic}: every rank sends the slabs of its CIC patch
     * ({@code workspace}) to the ranks that own them, which add them to {@code rhogrid}. Pairs of ranks
     * meet at {@code level = rank ^ peer}; both sides of a pair take the same decision on skipping it. If
     * the slabs of the receiver are not contiguous in the patch, the ones in between travel too and the
     * receiver ignores them.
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
                    if (slabToTask[slabX % grid] == recvTask) {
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
                    if (slabToTask[slabX % grid] == sendTask) {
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
                        comm.sendrecv(workspace, sendOff, sendCount, recvTask, TAG_PERIODIC_A,
                                forcegrid, 0, recvCount, recvTask, TAG_PERIODIC_A);
                    } else if (sendCount > 0) {
                        System.arraycopy(workspace, sendOff, forcegrid, 0, sendCount);
                    }

                    for (int slabX = recvmin; slabX <= recvmax; slabX++) {
                        int slabXX = (slabX % grid) - firstSlabOfTask[thisTask];

                        if (slabXX >= 0 && slabXX < slabsPerTask[thisTask]) {
                            for (int slabY = meshminList[3 * recvTask + 1];
                                    slabY <= meshmaxList[3 * recvTask + 1] + 1; slabY++) {
                                int slabYY = slabY;
                                if (slabYY >= grid) {
                                    slabYY -= grid;
                                }

                                for (int slabZ = meshminList[3 * recvTask + 2];
                                        slabZ <= meshmaxList[3 * recvTask + 2] + 1; slabZ++) {
                                    int slabZZ = slabZ;
                                    if (slabZZ >= grid) {
                                        slabZZ -= grid;
                                    }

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

    /** Multiplies the density spectrum with the Green's function, over the local transposed y slab. */
    private void applyGreensFunction() {
        int ip = 0;
        for (int y = slabstartY; y < slabstartY + nslabY; y++) {
            int ky = y > grid / 2 ? y - grid : y;
            for (int x = 0; x < grid; x++) {
                int kx = x > grid / 2 ? x - grid : x;
                for (int z = 0; z < grid / 2 + 1; z++, ip++) {
                    int k2 = kx * kx + ky * ky + z * z;

                    if (k2 > 0) {
                        double smth = smoothing[k2];

                        if (deconvolve) {
                            double ff = 1 / (sinc[x] * sinc[y] * sinc[z]);
                            smth *= ff * ff * ff * ff;
                        }

                        rhogrid[2 * ip] *= smth;
                        rhogrid[2 * ip + 1] *= smth;
                    }
                }
            }
        }

        // Also true on a rank without slabs, where it clears two unused elements, as in C.
        if (slabstartY == 0) {
            rhogrid[0] = 0.0;
            rhogrid[1] = 0.0;
        }
    }

    /**
     * The second exchange of {@code pmforce_periodic}: every rank sends the potential of its slabs
     * ({@code rhogrid}) that fall inside the patch of a peer, extended by two cells below and three above
     * and wrapped around the box, and receives into {@code workspace} the potential of its own extended
     * patch. The slabs of a rank can form two separate ranges of the patch; each one is a message
     * ({@code rep}), and a direction with a single range sends an empty second one.
     */
    private void exchangePotential(int thisTask, int ntask, int grid2, int[] meshmin, int[] meshmax,
            int[] meshminList, int[] meshmaxList) {
        int dimy = meshmax[1] - meshmin[1] + 6;
        int dimz = meshmax[2] - meshmin[2] + 6;

        int[] contSendmin = new int[2];
        int[] contSendmax = new int[2];
        int[] contRecvmin = new int[2];
        int[] contRecvmax = new int[2];

        for (int level = 0; level < (1 << pTask); level++) { /* note: for level=0, target is the same task */
            int sendTask = thisTask;
            int recvTask = thisTask ^ level;

            if (recvTask < ntask) {
                /* check how much we have to send */
                int sendmin = 2 * grid;
                int sendmax = -grid;
                for (int slabX = meshminList[3 * recvTask] - 2; slabX < meshmaxList[3 * recvTask] + 4; slabX++) {
                    if (slabToTask[(slabX + grid) % grid] == sendTask) {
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
                    if (slabToTask[(slabX + grid) % grid] == recvTask) {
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

                    int ncont = 1;
                    contSendmin[0] = sendmin;
                    contSendmax[0] = sendmax;
                    contSendmin[1] = sendmax + 1;
                    contSendmax[1] = sendmax;

                    contRecvmin[0] = recvmin;
                    contRecvmax[0] = recvmax;
                    contRecvmin[1] = recvmax + 1;
                    contRecvmax[1] = recvmax;

                    for (int slabX = sendmin; slabX <= sendmax; slabX++) {
                        if (slabToTask[(slabX + grid) % grid] != thisTask) {
                            /* non-contiguous */
                            contSendmax[0] = slabX - 1;
                            while (slabToTask[(slabX + grid) % grid] != thisTask) {
                                slabX++;
                            }
                            contSendmin[1] = slabX;
                            ncont++;
                        }
                    }

                    for (int slabX = recvmin; slabX <= recvmax; slabX++) {
                        if (slabToTask[(slabX + grid) % grid] != recvTask) {
                            /* non-contiguous */
                            contRecvmax[0] = slabX - 1;
                            while (slabToTask[(slabX + grid) % grid] != recvTask) {
                                slabX++;
                            }
                            contRecvmin[1] = slabX;
                            if (ncont == 1) {
                                ncont++;
                            }
                        }
                    }

                    for (int rep = 0; rep < ncont; rep++) {
                        sendmin = contSendmin[rep];
                        sendmax = contSendmax[rep];
                        recvmin = contRecvmin[rep];
                        recvmax = contRecvmax[rep];

                        /* prepare what we want to send */
                        if (sendmax - sendmin >= 0) {
                            for (int slabX = sendmin; slabX <= sendmax; slabX++) {
                                int slabXX = ((slabX + grid) % grid) - firstSlabOfTask[thisTask];

                                for (int slabY = meshminList[3 * recvTask + 1] - 2;
                                        slabY < meshmaxList[3 * recvTask + 1] + 4; slabY++) {
                                    int slabYY = (slabY + grid) % grid;

                                    for (int slabZ = meshminList[3 * recvTask + 2] - 2;
                                            slabZ < meshmaxList[3 * recvTask + 2] + 4; slabZ++) {
                                        int slabZZ = (slabZ + grid) % grid;

                                        forcegrid[((slabX - sendmin) * recvDimy
                                                + (slabY - (meshminList[3 * recvTask + 1] - 2))) * recvDimz
                                                + slabZ - (meshminList[3 * recvTask + 2] - 2)] =
                                                rhogrid[grid * grid2 * slabXX + grid2 * slabYY + slabZZ];
                                    }
                                }
                            }
                        }

                        int recvCount = (recvmax - recvmin + 1) * dimy * dimz;
                        // C passes the pointer even when nothing is received; Java rejects a bad offset.
                        int recvOff = recvCount > 0 ? (recvmin - (meshmin[0] - 2)) * dimy * dimz : 0;
                        if (level > 0) {
                            int sendCount = (sendmax - sendmin + 1) * recvDimy * recvDimz;
                            comm.sendrecv(forcegrid, 0, sendCount, recvTask, TAG_PERIODIC_B,
                                    workspace, recvOff, recvCount, recvTask, TAG_PERIODIC_B);
                        } else if (recvCount > 0) {
                            System.arraycopy(forcegrid, 0, workspace, recvOff, recvCount);
                        }
                    }
                }
            }
        }
    }

    /**
     * The last part of {@code pmforce_periodic}: for each dimension, the force field of the local patch by
     * 4-point finite differences of the potential in {@code workspace}, then its CIC interpolation added
     * to {@code gravPM}.
     */
    private void differenceAndReadOut(double[] pos, double[] gravPM, int numPart, int[] meshmin, int[] meshmax,
            double fac) {
        int dimy = meshmax[1] - meshmin[1] + 2;
        int dimz = meshmax[2] - meshmin[2] + 2;

        int recvDimy = meshmax[1] - meshmin[1] + 6;
        int recvDimz = meshmax[2] - meshmin[2] + 6;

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
                                        * (workspace[((xl + 2) * recvDimy + (yl + 2)) * recvDimz + (zl + 2)]
                                                - workspace[((xr + 2) * recvDimy + (yr + 2)) * recvDimz + (zr + 2)])
                                        - (1.0 / 6)
                                        * (workspace[((xll + 2) * recvDimy + (yll + 2)) * recvDimz + (zll + 2)]
                                                - workspace[((xrr + 2) * recvDimy + (yrr + 2)) * recvDimz + (zrr + 2)]));
                    }
                }
            }

            /* read out the forces */
            for (int i = 0; i < numPart; i++) {
                int slabX = cell(pos[3 * i]);
                double dx = toSlabFac * pos[3 * i] - slabX;
                slabX -= meshmin[0];
                int slabXX = slabX + 1;

                int slabY = cell(pos[3 * i + 1]);
                double dy = toSlabFac * pos[3 * i + 1] - slabY;
                slabY -= meshmin[1];
                int slabYY = slabY + 1;

                int slabZ = cell(pos[3 * i + 2]);
                double dz = toSlabFac * pos[3 * i + 2] - slabZ;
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
}
