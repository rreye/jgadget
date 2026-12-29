// SPDX-License-Identifier: GPL-3.0-or-later
// Derived from Gadget-2 (hydra.c: hydro_evaluate), (c) 2005 Volker Springel.
package es.udc.gac.jgadget.sph;

import static es.udc.gac.jgadget.units.PhysicalConstants.GAMMA;

import es.udc.gac.jgadget.gravity.tree.Octree;
import es.udc.gac.jgadget.numeric.Periodic;
import es.udc.gac.jgadget.particles.Particles;

/**
 * SPH force sums of Gadget-2 ({@code hydro_evaluate}) for one target point: the pressure plus artificial viscosity
 * acceleration, the viscous entropy rate and the maximum signal velocity, summed over the pairs found by
 * {@link NeighbourSearch#findPairs} in tree-walk order. The sums are raw: the final factor
 * {@code GAMMA_MINUS1 / (hubble_a2 * rho^GAMMA_MINUS1)} of {@code DtEntropy} belongs to the driver. Neighbours are used
 * as stored (inactive ones with their drifted {@code Pressure}, {@code Density}, {@code Hsml}, {@code VelPred} and the
 * {@code DivVel}, {@code CurlVel}, {@code DhsmlDensityFactor} of their last density call). The viscosity limiter is on
 * ({@code NOVISCOSITYLIMITER} undefined); in a periodic box the separations are those of the nearest image. Not thread
 * safe (the neighbour list is shared scratch); allocation free.
 */
public final class HydroEvaluator {

    /** The accumulated sums; owned by the caller and overwritten by every {@link #evaluate} call. */
    public static final class Sums {
        public double acc0;
        public double acc1;
        public double acc2;
        public double dtEntropy;
        public double maxSignalVel;
    }

    private final Octree tree;
    private final Particles particles;
    private final NeighbourSearch ngb;
    private final double boxSize;
    private final double boxHalf;
    private final double artBulkViscConst;
    private final double timebaseInterval;
    private final int[] start = new int[1];
    private HydroFactors factors = HydroFactors.at(0, false, null);

    /**
     * @param artBulkViscConst {@code All.ArtBulkViscConst}
     * @param timebaseInterval {@code All.Timebase_interval}, the length of one integer time unit
     */
    public HydroEvaluator(Octree tree, Particles p, NeighbourSearch ngb, double artBulkViscConst,
            double timebaseInterval) {
        this(tree, p, ngb, artBulkViscConst, timebaseInterval, 0);
    }

    /**
     * @param artBulkViscConst {@code All.ArtBulkViscConst}
     * @param timebaseInterval {@code All.Timebase_interval}, the length of one integer time unit
     * @param periodicBox      side of the periodic box, 0 if not periodic
     */
    public HydroEvaluator(Octree tree, Particles p, NeighbourSearch ngb, double artBulkViscConst,
            double timebaseInterval, double periodicBox) {
        this.tree = tree;
        this.particles = p;
        this.ngb = ngb;
        this.artBulkViscConst = artBulkViscConst;
        this.timebaseInterval = timebaseInterval;
        this.boxSize = periodicBox;
        this.boxHalf = 0.5 * periodicBox;
    }

    /** Sets the comoving factors of the current time (initially those of a non-comoving run, all 1). */
    public void setFactors(HydroFactors f) {
        this.factors = f;
    }

    /**
     * Evaluates the sums for a target at {@code (px,py,pz)} with velocity {@code (vx,vy,vz)} ({@code VelPred}),
     * smoothing length {@code h} and the given gas data.
     *
     * @param f1 the target's Balsara factor, computed by the caller as hydra.c:380-382 / 159-161
     * @param timestep the target's {@code Ti_endstep - Ti_begstep}
     * @param exportFlag per-rank flags set for the pseudo particles reached; null for imported targets
     */
    public void evaluate(double px, double py, double pz, double vx, double vy, double vz, double h, double mass,
            double rho, double pressure, double f1, double dhsmlFactor, int timestep, boolean[] exportFlag,
            Sums out) {
        final double[] pos = particles.pos();
        final double[] velPred = particles.velPred();
        final double[] pMass = particles.mass();
        final double[] sphHsml = particles.hsml();
        final double[] sphDensity = particles.density();
        final double[] sphPressure = particles.pressure();
        final double[] sphDivVel = particles.divVel();
        final double[] sphCurlVel = particles.curlVel();
        final double[] sphDhsmlFactor = particles.dhsmlDensityFactor();
        final int[] tiBegStep = particles.tiBegStep();
        final int[] tiEndStep = particles.tiEndStep();
        final int[] list = ngb.list();
        final boolean comoving = factors.comoving();
        final double hubbleA2 = factors.hubbleA2();
        final double facMu = factors.facMu();
        final double facVsicFix = factors.facVsicFix();

        final double soundspeedI = Math.sqrt(GAMMA * pressure / rho);

        double acc0 = 0;
        double acc1 = 0;
        double acc2 = 0;
        double dtEntropy = 0;
        double maxSignalVel = 0;

        final double pOverRho2I = pressure / (rho * rho) * dhsmlFactor;
        final double hI2 = h * h;

        start[0] = tree.rootNode();
        do {
            final int numngb = ngb.findPairs(px, py, pz, h, start, exportFlag);
            for (int n = 0; n < numngb; n++) {
                final int j = list[n];
                double dx = px - pos[3 * j];
                double dy = py - pos[3 * j + 1];
                double dz = pz - pos[3 * j + 2];
                if (boxSize > 0) { // closest image in the periodic box
                    dx = Periodic.nearest(dx, boxSize, boxHalf);
                    dy = Periodic.nearest(dy, boxSize, boxHalf);
                    dz = Periodic.nearest(dz, boxSize, boxHalf);
                }
                final double r2 = dx * dx + dy * dy + dz * dz;
                final double hJ = sphHsml[j];
                if (r2 < hI2 || r2 < hJ * hJ) {
                    final double r = Math.sqrt(r2);
                    if (r > 0) {
                        final double rhoJ = sphDensity[j];
                        double pOverRho2J = sphPressure[j] / (rhoJ * rhoJ);
                        // from the unscaled p/rho^2, before the DhsmlDensityFactor below
                        final double soundspeedJ = Math.sqrt(GAMMA * pOverRho2J * rhoJ);
                        final double dvx = vx - velPred[3 * j];
                        final double dvy = vy - velPred[3 * j + 1];
                        final double dvz = vz - velPred[3 * j + 2];
                        final double vdotr = dx * dvx + dy * dvy + dz * dvz;

                        final double vdotr2;
                        if (comoving) {
                            vdotr2 = vdotr + hubbleA2 * r2;
                        } else {
                            vdotr2 = vdotr;
                        }

                        final double dwkI;
                        if (r2 < hI2) {
                            final double hinv = 1.0 / h;
                            final double hinv4 = hinv * hinv * hinv * hinv;
                            dwkI = Kernel.dwk(r * hinv, hinv4);
                        } else {
                            dwkI = 0;
                        }

                        final double dwkJ;
                        if (r2 < hJ * hJ) {
                            final double hinv = 1.0 / hJ;
                            final double hinv4 = hinv * hinv * hinv * hinv;
                            dwkJ = Kernel.dwk(r * hinv, hinv4);
                        } else {
                            dwkJ = 0;
                        }

                        if (soundspeedI + soundspeedJ > maxSignalVel) {
                            maxSignalVel = soundspeedI + soundspeedJ;
                        }

                        double visc;
                        if (vdotr2 < 0) { // artificial viscosity
                            final double muIj = facMu * vdotr2 / r; // negative
                            final double vsig = soundspeedI + soundspeedJ - 3 * muIj;
                            if (vsig > maxSignalVel) {
                                maxSignalVel = vsig;
                            }
                            final double rhoIj = 0.5 * (rho + rhoJ);
                            final double f2 = Math.abs(sphDivVel[j]) / (Math.abs(sphDivVel[j]) + sphCurlVel[j]
                                    + 0.0001 * soundspeedJ / facMu / hJ);
                            visc = 0.25 * artBulkViscConst * vsig * (-muIj) / rhoIj * (f1 + f2);

                            // viscosity limiter: the viscous acceleration must not be too large
                            final double dt = Math.max(timestep, tiEndStep[j] - tiBegStep[j]) * timebaseInterval;
                            if (dt > 0 && (dwkI + dwkJ) < 0) {
                                visc = dmin(visc, 0.5 * facVsicFix * vdotr2
                                        / (0.5 * (mass + pMass[j]) * (dwkI + dwkJ) * r * dt));
                            }
                        } else {
                            visc = 0;
                        }

                        pOverRho2J *= sphDhsmlFactor[j];

                        final double hfcVisc = 0.5 * pMass[j] * visc * (dwkI + dwkJ) / r;
                        final double hfc = hfcVisc + pMass[j] * (pOverRho2I * dwkI + pOverRho2J * dwkJ) / r;

                        acc0 -= hfc * dx;
                        acc1 -= hfc * dy;
                        acc2 -= hfc * dz;
                        dtEntropy += 0.5 * hfcVisc * vdotr2;
                    }
                }
            }
        } while (start[0] >= 0);

        out.acc0 = acc0;
        out.acc1 = acc1;
        out.acc2 = acc2;
        out.dtEntropy = dtEntropy;
        out.maxSignalVel = maxSignalVel;
    }

    /** C {@code dmin}: {@code x < y ? x : y} (unlike {@link Math#min} for NaN and signed zeros). */
    private static double dmin(double x, double y) {
        return x < y ? x : y;
    }
}
