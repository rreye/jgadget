// SPDX-License-Identifier: GPL-3.0-or-later
// Derived from Gadget-2 (longrange.c: long_range_init_regionsize, long_range_force), (c) 2005 Volker Springel.
package es.udc.gac.jgadget.gravity.pm;

import es.udc.gac.jgadget.comm.Communicator;
import es.udc.gac.jgadget.comm.RankLocalException;
import es.udc.gac.jgadget.particles.Particles;
import java.util.Arrays;
import java.util.function.Consumer;

/**
 * Driver of the long-range (PM) force ({@code longrange.c} with {@code PLACEHIGHRESREGION} off,
 * {@code NOGRAVITY} not handled). It owns the PM solver setup and fills
 * {@link Particles#gravPM()}.
 *
 * <p>Isolated, non-periodic runs (the constructor): it also owns the placement of the PM mesh. Here
 * {@code pmGrid} is {@code PMGRID}; the FFT mesh and the {@link PmRegion} use {@code 2 * pmGrid}.
 *
 * <p>Periodic runs ({@link #periodic(Communicator, Particles, int, double, double)}): the mesh is
 * the box itself ({@link PmPeriodic}, {@code pmGrid} cells per dimension), there is no region and no
 * cosmological term.
 *
 * <p>All the methods are collective: every rank of the communicator calls them, in the same order.
 */
public final class LongRange {

    /** Computes the PM force ({@link PmNonperiodic#force}); a seam so that tests can seed failures. */
    @FunctionalInterface
    interface MeshForce {
        /**
         * Adds the PM force to {@code p.gravPM()}.
         *
         * @return {@code 0} on success, {@code 1} (on every rank) if a particle lies outside the region
         */
        int force(PmRegion r, Particles p, double g);
    }

    private final Communicator comm;
    private final Particles particles;
    private final int pmGrid;
    private final double enlargeRegion;
    private final double g;
    private final double hubble;
    private final double omega0;
    private final double omegaLambda;
    private final boolean comoving;
    private final MeshForce mesh;
    /** The solver of a periodic run, or {@code null} for an isolated one. */
    private final PmPeriodic periodicMesh;
    private PmRegion region;
    /** Told the description of the new region at every retry of {@link #force}, or {@code null}. */
    private Consumer<String> regionListener;

    /**
     * Sets up the PM solver ({@code long_range_init}: slabs and kernel). Collective.
     *
     * @param c             communicator of all ranks
     * @param p             local particles, whose {@code pos()}, {@code mass()} and {@code gravPM()} are used
     * @param pmGrid        {@code PMGRID}: a power of two, at least 8 (the FFT mesh is {@code 2 * pmGrid} per dimension)
     * @param enlargeRegion {@code ENLARGEREGION} factor, or 0 when absent
     * @param g             gravitational constant {@code All.G}
     * @param hubble        {@code All.Hubble}, the Hubble constant in internal units (not H(a));
     *                      the value of {@code Units.hubble()}
     * @param omega0        {@code All.Omega0}
     * @param omegaLambda   {@code All.OmegaLambda}
     * @param comoving      {@code All.ComovingIntegrationOn != 0}
     * @throws IllegalArgumentException if {@code pmGrid} is not a power of two of at least 8
     */
    public LongRange(Communicator c, Particles p, int pmGrid, double enlargeRegion, double g, double hubble,
            double omega0, double omegaLambda, boolean comoving) {
        this(c, p, pmGrid, enlargeRegion, g, hubble, omega0, omegaLambda, comoving, solver(c, pmGrid));
    }

    /** As the public constructor, with the given mesh solver instead of the real one (tests only). */
    LongRange(Communicator c, Particles p, int pmGrid, double enlargeRegion, double g, double hubble,
            double omega0, double omegaLambda, boolean comoving, MeshForce mesh) {
        checkPmGrid(pmGrid);
        this.comm = c;
        this.particles = p;
        this.pmGrid = pmGrid;
        this.enlargeRegion = enlargeRegion;
        this.g = g;
        this.hubble = hubble;
        this.omega0 = omega0;
        this.omegaLambda = omegaLambda;
        this.comoving = comoving;
        this.mesh = mesh;
        this.periodicMesh = null;
    }

    /** A periodic driver: the fields of the region and of the cosmological term are not used. */
    private LongRange(Communicator c, Particles p, int pmGrid, double g, PmPeriodic periodicMesh) {
        this.comm = c;
        this.particles = p;
        this.pmGrid = pmGrid;
        this.enlargeRegion = 0;
        this.g = g;
        this.hubble = 0;
        this.omega0 = 0;
        this.omegaLambda = 0;
        this.comoving = false;
        this.mesh = null;
        this.periodicMesh = periodicMesh;
    }

    /**
     * The long-range force of a periodic run ({@code long_range_init}: {@code pm_init_periodic}). Collective.
     *
     * @param c       communicator of all ranks
     * @param p       local particles; at every {@link #force} their positions must lie in {@code [0, boxSize]}
     * @param pmGrid  {@code PMGRID}: a power of two, at least 8
     * @param boxSize {@code All.BoxSize}, positive
     * @param g       gravitational constant {@code All.G}
     * @throws IllegalArgumentException if {@code pmGrid} or {@code boxSize} is not valid
     */
    public static LongRange periodic(Communicator c, Particles p, int pmGrid, double boxSize, double g) {
        return new LongRange(c, p, pmGrid, g, PmPeriodic.create(c, pmGrid, boxSize));
    }

    /** Whether this is the driver of a periodic run. */
    public boolean periodic() {
        return periodicMesh != null;
    }

    /**
     * Scale of the short-range/long-range split, {@code All.Asmth[0]}.
     *
     * @throws IllegalStateException in an isolated run before {@link #initRegion()}
     */
    public double asmth() {
        return periodicMesh != null ? periodicMesh.asmth() : region().asmth();
    }

    /**
     * Cut-off radius of the short-range force, {@code All.Rcut[0]}.
     *
     * @throws IllegalStateException in an isolated run before {@link #initRegion()}
     */
    public double rcut() {
        return periodicMesh != null ? periodicMesh.rcut() : region().rcut();
    }

    private static MeshForce solver(Communicator c, int pmGrid) {
        checkPmGrid(pmGrid);
        PmNonperiodic pm = PmNonperiodic.create(c, pmGrid);
        return pm::force;
    }

    /**
     * {@code PmRegion} needs a mesh of more than 10 cells ({@code 2 * pmGrid > 10}) and the FFT a
     * power of two; both hold for a power of two of at least 8.
     */
    private static void checkPmGrid(int pmGrid) {
        if (pmGrid < 8 || (pmGrid & (pmGrid - 1)) != 0) {
            throw new IllegalArgumentException("PMGRID must be a power of two of at least 8, got " + pmGrid);
        }
    }

    /**
     * {@code long_range_init_regionsize}: places the PM mesh on the bounding box of the particles
     * ({@code pm_init_regionsize}) and keeps it. (The kernel setup that C repeats here depends only on the
     * mesh size in units of the region, so it is done once, at construction.)
     *
     * @return the new region
     * @throws IllegalStateException in a periodic run, or on every rank when the particles have no extent
     */
    public PmRegion initRegion() {
        if (periodicMesh != null) {
            throw new IllegalStateException("a periodic run has no PM region");
        }
        region = PmRegion.init(comm, particles, 2 * pmGrid, enlargeRegion);
        return region;
    }

    /**
     * {@code long_range_init_regionsize} with {@code RestartFlag == 1}: keeps the region of the restart file instead of
     * placing the mesh on the particles. Local.
     *
     * @throws IllegalStateException in a periodic run
     * @throws IllegalArgumentException if {@code r} is for another mesh size
     */
    public void restoreRegion(PmRegion r) {
        if (periodicMesh != null) {
            throw new IllegalStateException("a periodic run has no PM region");
        }
        if (r.grid() != 2 * pmGrid) {
            throw new IllegalArgumentException("PM region for a mesh of " + r.grid() + ", not " + 2 * pmGrid);
        }
        region = r;
    }

    /**
     * Sets the listener that {@link #force} calls with {@link PmRegion#describe()} of the new region every time it
     * places the mesh anew because a particle lay outside ({@code pm_init_regionsize} prints the region on task 0,
     * so the caller prints the text there). {@link #initRegion()} does not call it. The listener of every rank is
     * called, as the retry is collective. It has no effect in a periodic run, which has no region to place.
     *
     * @param listener the listener, or {@code null} for none
     */
    public void setRegionListener(Consumer<String> listener) {
        this.regionListener = listener;
    }

    /**
     * {@code long_range_force}: sets {@code gravPM} of the local particles to the PM force plus, in an
     * isolated run, the cosmological term. There, if a particle lies outside the region, the region is placed
     * anew and the force recomputed once.
     *
     * @throws IllegalStateException if {@link #initRegion()} has not been called in an isolated run
     * @throws RankLocalException    in a periodic run, if a particle lies outside the box: thrown by the rank that
     *     holds it alone, while the others may stay blocked in the collective calls; in an isolated one,
     *     with 68687 on every rank if a particle is still outside the new region.
     *     Without {@code ENLARGEREGION} an extreme particle can lie one ulp outside the region placed on it,
     *     as in Gadget-2.
     */
    public void force() {
        if (periodicMesh != null) {
            Arrays.fill(particles.gravPM(), 0, 3 * particles.count(), 0.0);
            periodicMesh.force(particles, g); // adds to gravPM
            return;
        }
        if (region == null) {
            throw new IllegalStateException("initRegion() must be called before force()");
        }
        final int n = particles.count();
        final double[] gravPM = particles.gravPM();
        final double[] pos = particles.pos();
        Arrays.fill(gravPM, 0, 3 * n, 0.0);

        int i = mesh.force(region, particles, g);
        if (i == 1) { /* a particle lay outside the allowed range */
            initRegion();
            if (regionListener != null) {
                regionListener.accept(region.describe());
            }
            i = mesh.force(region, particles, g); /* try again */
        }
        if (i == 1) {
            throw new RankLocalException("A particle lies outside the isolated PM mesh region even after placing"
                    + " it anew (ThisTask=" + comm.rank() + ", Gadget-2 endrun 68687)");
        }

        if (comoving) {
            double fac = 0.5 * hubble * hubble * omega0;
            for (int k = 0; k < n; k++) {
                for (int j = 0; j < 3; j++) {
                    gravPM[3 * k + j] += fac * pos[3 * k + j];
                }
            }
        } else {
            /* vacuum energy in physical coordinates */
            double fac = omegaLambda * hubble * hubble;
            for (int k = 0; k < n; k++) {
                for (int j = 0; j < 3; j++) {
                    gravPM[3 * k + j] += fac * pos[3 * k + j];
                }
            }
        }
    }

    /**
     * The current placement of the mesh.
     *
     * @throws IllegalStateException if {@link #initRegion()} has not been called (never possible in a periodic run)
     */
    public PmRegion region() {
        if (region == null) {
            throw new IllegalStateException("initRegion() has not been called");
        }
        return region;
    }
}
