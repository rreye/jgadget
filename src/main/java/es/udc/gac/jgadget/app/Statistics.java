// SPDX-License-Identifier: GPL-3.0-or-later
// Derived from Gadget-2 (global.c, compute_global_quantities_of_system), (c) 2005 Volker Springel.
package es.udc.gac.jgadget.app;

import static es.udc.gac.jgadget.units.PhysicalConstants.GAMMA_MINUS1;

import es.udc.gac.jgadget.comm.Communicator;
import es.udc.gac.jgadget.comm.ReduceOp;
import es.udc.gac.jgadget.comm.SerialCommunicator;
import es.udc.gac.jgadget.cosmology.DriftKickTables;
import es.udc.gac.jgadget.cosmology.Timeline;
import es.udc.gac.jgadget.integrate.PmSteps;
import es.udc.gac.jgadget.particles.Particles;
import java.util.Arrays;

/**
 * Global quantities of the particle system ({@code compute_global_quantities_of_system} of
 * {@code global.c}).
 *
 * <p>Collective, as C: every rank sums its own particles in particle order, the per-type sums
 * ({@code MassComp}, {@code EnergyPotComp}, {@code EnergyIntComp}, {@code EnergyKinComp},
 * {@code MomentumComp}, {@code AngMomentumComp}, {@code CenterOfMassComp}) are reduced with
 * {@code SUM} to rank 0 (global.c:118-127), rank 0 derives the totals, the centers of mass and the
 * norms from the reduced sums, and the whole state is broadcast so that every rank returns the
 * same {@link SystemState} (global.c:197). The order in which the reduction adds the ranks'
 * partial sums is that of the communicator backend; on one process the result is bit for bit the
 * single-process sum. The seven reductions of C are made as one element-wise reduction of the
 * seven arrays packed together, which gives the same sums.
 *
 * <p>As in C, the velocities are first predicted from the middle of each particle's step to
 * {@code tiCurrent} with its current acceleration ({@code vel + gravAccel * dt_gravkick}), so the
 * kinetic energy, momentum and angular momentum refer to the current time. A gas particle also
 * gets its hydrodynamical kick ({@code += hydroAccel * dt_hydrokick}, a second, separate addition,
 * with {@code dt_hydrokick} from {@link DriftKickTables#hydroKickFactor} in comoving runs), and
 * contributes to {@code EnergyIntComp[0]} with its predicted entropy
 * {@code entr = entropy + dtEntropy * dt_entr}, where {@code dt_entr} is always
 * {@code (tiCurrent - (tiBeg + tiEnd) / 2) * Timebase_interval} (integer midpoint, even in
 * comoving runs): {@code mass * (entr / GAMMA_MINUS1 * pow(density / a3, GAMMA_MINUS1))}
 * (non-ISOTHERM_EQS; {@code a3 = a^3}, 1 if not comoving). The gas particles are the first
 * {@code gasCount} ones.
 *
 * <p>The potential energies are {@code 0.5 * m * Potential / a} summed per type; the potentials
 * are only computed with {@code COMPUTE_POTENTIAL_ENERGY} (C leaves {@code Potential} at 0
 * without it), and without them the potential energies are 0. With {@code PMGRID} the velocities also
 * get the long-range kick (global.c:79-86). The positions are used as they are, not wrapped into a
 * periodic box, as in C. Not ported: {@code ISOTHERM_EQS}.
 */
public final class Statistics {

    private static final int NTYPES = 6;
    /** Packed per-type sums: 4 scalars and 3 vectors (without their norm slot) per type. */
    private static final int PACKED = NTYPES * (4 + 3 * 3);
    /** Packed state: 5 scalars, 3 vectors of 4, 5 per-type scalars and 3 per-type vectors of 4. */
    private static final int STATE = 5 + 3 * 4 + NTYPES * (5 + 3 * 4);

    private Statistics() {
    }

    /**
     * The fields of C's {@code struct state_of_system}. Vectors have 4 entries: the 3 components
     * and the norm. The {@code *Comp} arrays are indexed by particle type. The arrays belong to
     * the record and must not be modified.
     */
    public record SystemState(
            double mass,
            double energyKin,
            double energyPot,
            double energyInt,
            double energyTot,
            double[] momentum,
            double[] angMomentum,
            double[] centerOfMass,
            double[] massComp,
            double[] energyKinComp,
            double[] energyPotComp,
            double[] energyIntComp,
            double[] energyTotComp,
            double[][] momentumComp,
            double[][] angMomentumComp,
            double[][] centerOfMassComp) {
    }

    /**
     * Computes the global quantities at {@code tiCurrent}, without potential energy.
     *
     * @param tables drift/kick tables; only used (and required) when the timeline is comoving
     */
    public static SystemState compute(Particles p, Timeline timeline, DriftKickTables tables, int tiCurrent) {
        return compute(p, timeline, tables, tiCurrent, null);
    }

    /**
     * Computes the global quantities at {@code tiCurrent}.
     *
     * @param tables drift/kick tables; only used (and required) when the timeline is comoving
     * @param potential the potential of each particle ({@code P[i].Potential}), or {@code null}
     *     for potential energies 0
     */
    public static SystemState compute(Particles p, Timeline timeline, DriftKickTables tables, int tiCurrent,
            double[] potential) {
        return compute(new SerialCommunicator(), p, timeline, tables, tiCurrent, null, potential);
    }

    /**
     * Computes the global quantities at {@code tiCurrent} over the particles of every rank of
     * {@code c}. Collective: every rank calls it, also one without particles, and every rank
     * returns rank 0's result.
     *
     * @param p this rank's particles
     * @param tables drift/kick tables; only used (and required) when the timeline is comoving
     * @param potential the potential of each local particle ({@code P[i].Potential}), or
     *     {@code null} for potential energies 0 (the same on every rank)
     */
    public static SystemState compute(Communicator c, Particles p, Timeline timeline, DriftKickTables tables,
            int tiCurrent, double[] potential) {
        return compute(c, p, timeline, tables, tiCurrent, null, potential);
    }

    /**
     * As {@link #compute(Communicator, Particles, Timeline, DriftKickTables, int, double[])} of a TreePM run:
     * the velocities also get the long-range kick {@code gravPM * dt_gravkick_pm} (global.c:79-86).
     *
     * @param pm the PM step state, or {@code null} for a run without PM (no long-range kick)
     */
    public static SystemState compute(Communicator c, Particles p, Timeline timeline, DriftKickTables tables,
            int tiCurrent, PmSteps pm, double[] potential) {
        final boolean comoving = timeline.comoving();
        if (comoving && tables == null) {
            throw new IllegalArgumentException("comoving statistics need drift/kick tables");
        }
        final double time = timeline.time(tiCurrent);
        final double a1 = comoving ? time : 1;
        final double a2 = comoving ? time * time : 1;
        final double a3 = comoving ? time * time * time : 1;
        final double interval = timeline.timebaseInterval();
        // global.c:79-84: dt_gravkick of the PM step, the same for every particle
        final double dtGravKickPm = pm != null ? pm.gravKickPm(tiCurrent) : 0;

        double[] massComp = new double[NTYPES];
        double[] energyKinComp = new double[NTYPES];
        double[] energyPotComp = new double[NTYPES];
        double[] energyIntComp = new double[NTYPES];
        double[][] momentumComp = new double[NTYPES][4];
        double[][] angMomentumComp = new double[NTYPES][4];
        double[][] centerOfMassComp = new double[NTYPES][4];

        final double[] pos = p.pos();
        final double[] vel = p.vel();
        final double[] acc = p.gravAccel();
        final double[] mass = p.mass();
        final byte[] type = p.type();
        final int[] tiBeg = p.tiBegStep();
        final int[] tiEnd = p.tiEndStep();
        final int n = p.count();
        final int gas = p.gasCount();
        final double[] entropy = p.entropy();
        final double[] dtEntropy = p.dtEntropy();
        final double[] density = p.density();
        final double[] hydroAccel = p.hydroAccel();
        final double[] gravPm = p.gravPM();
        for (int i = 0; i < n; i++) {
            int t = type[i];
            double m = mass[i];
            int tiMid = (tiBeg[i] + tiEnd[i]) / 2;
            double dtGravKick = comoving
                    ? tables.gravKickFactor(tiBeg[i], tiCurrent) - tables.gravKickFactor(tiBeg[i], tiMid)
                    : (tiCurrent - tiMid) * interval;
            double vx = vel[3 * i] + acc[3 * i] * dtGravKick;
            double vy = vel[3 * i + 1] + acc[3 * i + 1] * dtGravKick;
            double vz = vel[3 * i + 2] + acc[3 * i + 2] * dtGravKick;
            double x = pos[3 * i];
            double y = pos[3 * i + 1];
            double z = pos[3 * i + 2];
            double entr = 0;
            if (i < gas) {
                double dtEntr = (tiCurrent - tiMid) * interval;
                double dtHydroKick = comoving
                        ? tables.hydroKickFactor(tiBeg[i], tiCurrent) - tables.hydroKickFactor(tiBeg[i], tiMid)
                        : (tiCurrent - tiMid) * interval;
                vx += hydroAccel[3 * i] * dtHydroKick;
                vy += hydroAccel[3 * i + 1] * dtHydroKick;
                vz += hydroAccel[3 * i + 2] * dtHydroKick;
                entr = entropy[i] + dtEntropy[i] * dtEntr;
            }
            if (pm != null) {
                // global.c:85-86: vel[j] += P[i].GravPM[j] * dt_gravkick, after the gravity and hydro kicks
                vx += gravPm[3 * i] * dtGravKickPm;
                vy += gravPm[3 * i + 1] * dtGravKickPm;
                vz += gravPm[3 * i + 2] * dtGravKickPm;
            }

            massComp[t] += m;
            if (potential != null) {
                energyPotComp[t] += 0.5 * m * potential[i] / a1;
            }
            energyKinComp[t] += 0.5 * m * (vx * vx + vy * vy + vz * vz) / a2;

            if (i < gas) {
                double egyspec = entr / (GAMMA_MINUS1) * Math.pow(density[i] / a3, GAMMA_MINUS1);
                energyIntComp[0] += m * egyspec;
            }

            momentumComp[t][0] += m * vx;
            momentumComp[t][1] += m * vy;
            momentumComp[t][2] += m * vz;
            centerOfMassComp[t][0] += m * x;
            centerOfMassComp[t][1] += m * y;
            centerOfMassComp[t][2] += m * z;
            angMomentumComp[t][0] += m * (y * vz - z * vy);
            angMomentumComp[t][1] += m * (z * vx - x * vz);
            angMomentumComp[t][2] += m * (x * vy - y * vx);
        }

        // global.c:118-127: MPI_Reduce(SUM) of the per-type sums to task 0
        double[] local = new double[PACKED];
        int k = 0;
        for (int t = 0; t < NTYPES; t++) {
            local[k++] = massComp[t];
            local[k++] = energyPotComp[t];
            local[k++] = energyIntComp[t];
            local[k++] = energyKinComp[t];
            for (int j = 0; j < 3; j++) {
                local[k++] = momentumComp[t][j];
                local[k++] = angMomentumComp[t][j];
                local[k++] = centerOfMassComp[t][j];
            }
        }
        double[] sum = new double[PACKED];
        c.reduce(local, sum, PACKED, ReduceOp.SUM, 0);

        double[] packed = new double[STATE];
        if (c.rank() == 0) {
            k = 0;
            for (int t = 0; t < NTYPES; t++) {
                massComp[t] = sum[k++];
                energyPotComp[t] = sum[k++];
                energyIntComp[t] = sum[k++];
                energyKinComp[t] = sum[k++];
                for (int j = 0; j < 3; j++) {
                    momentumComp[t][j] = sum[k++];
                    angMomentumComp[t][j] = sum[k++];
                    centerOfMassComp[t][j] = sum[k++];
                }
            }
            pack(finish(massComp, energyKinComp, energyPotComp, energyIntComp, momentumComp, angMomentumComp,
                    centerOfMassComp), packed);
        }
        // global.c:197: everyone gets the result
        c.bcast(packed, 0, STATE, 0);
        // every rank, rank 0 included, returns the broadcast copy: bit for bit rank 0's values
        return unpack(packed);
    }

    /** The totals, the centers of mass and the norms from the global per-type sums (task 0 of C). */
    private static SystemState finish(double[] massComp, double[] energyKinComp, double[] energyPotComp,
            double[] energyIntComp, double[][] momentumComp, double[][] angMomentumComp,
            double[][] centerOfMassComp) {
        double[] energyTotComp = new double[NTYPES];
        for (int t = 0; t < NTYPES; t++) {
            energyTotComp[t] = energyKinComp[t] + energyPotComp[t] + energyIntComp[t];
        }
        double totMass = 0;
        double energyKin = 0;
        double energyPot = 0;
        double energyInt = 0;
        double energyTot = 0;
        double[] momentum = new double[4];
        double[] angMomentum = new double[4];
        double[] centerOfMass = new double[4];
        for (int t = 0; t < NTYPES; t++) {
            totMass += massComp[t];
            energyKin += energyKinComp[t];
            energyPot += energyPotComp[t];
            energyInt += energyIntComp[t];
            energyTot += energyTotComp[t];
            for (int j = 0; j < 3; j++) {
                momentum[j] += momentumComp[t][j];
                angMomentum[j] += angMomentumComp[t][j];
                centerOfMass[j] += centerOfMassComp[t][j];
            }
        }
        for (int t = 0; t < NTYPES; t++) {
            if (massComp[t] > 0) {
                for (int j = 0; j < 3; j++) {
                    centerOfMassComp[t][j] /= massComp[t];
                }
            }
        }
        if (totMass > 0) {
            for (int j = 0; j < 3; j++) {
                centerOfMass[j] /= totMass;
            }
        }
        for (int t = 0; t < NTYPES; t++) {
            setNorm(centerOfMassComp[t]);
            setNorm(momentumComp[t]);
            setNorm(angMomentumComp[t]);
        }
        setNorm(centerOfMass);
        setNorm(momentum);
        setNorm(angMomentum);

        return new SystemState(totMass, energyKin, energyPot, energyInt, energyTot, momentum, angMomentum,
                centerOfMass, massComp, energyKinComp, energyPotComp, energyIntComp, energyTotComp,
                momentumComp, angMomentumComp, centerOfMassComp);
    }

    /** Writes {@code s} into {@code out} in the order read by {@link #unpack}. */
    private static void pack(SystemState s, double[] out) {
        int k = 0;
        out[k++] = s.mass();
        out[k++] = s.energyKin();
        out[k++] = s.energyPot();
        out[k++] = s.energyInt();
        out[k++] = s.energyTot();
        for (double[] v : new double[][] {s.momentum(), s.angMomentum(), s.centerOfMass()}) {
            System.arraycopy(v, 0, out, k, 4);
            k += 4;
        }
        for (double[] v : new double[][] {s.massComp(), s.energyKinComp(), s.energyPotComp(), s.energyIntComp(),
                s.energyTotComp()}) {
            System.arraycopy(v, 0, out, k, NTYPES);
            k += NTYPES;
        }
        for (double[][] m : new double[][][] {s.momentumComp(), s.angMomentumComp(), s.centerOfMassComp()}) {
            for (int t = 0; t < NTYPES; t++) {
                System.arraycopy(m[t], 0, out, k, 4);
                k += 4;
            }
        }
    }

    /** The state packed by {@link #pack}. */
    private static SystemState unpack(double[] in) {
        int k = 5;
        double[][] vec = new double[3][];
        for (int v = 0; v < 3; v++) {
            vec[v] = Arrays.copyOfRange(in, k, k + 4);
            k += 4;
        }
        double[][] comp = new double[5][];
        for (int v = 0; v < 5; v++) {
            comp[v] = Arrays.copyOfRange(in, k, k + NTYPES);
            k += NTYPES;
        }
        double[][][] compVec = new double[3][NTYPES][];
        for (int v = 0; v < 3; v++) {
            for (int t = 0; t < NTYPES; t++) {
                compVec[v][t] = Arrays.copyOfRange(in, k, k + 4);
                k += 4;
            }
        }
        return new SystemState(in[0], in[1], in[2], in[3], in[4], vec[0], vec[1], vec[2], comp[0], comp[1],
                comp[2], comp[3], comp[4], compVec[0], compVec[1], compVec[2]);
    }

    /** Stores the norm of the first 3 components in {@code v[3]}, summed in C's order. */
    private static void setNorm(double[] v) {
        double s = 0;
        for (int j = 0; j < 3; j++) {
            s += v[j] * v[j];
        }
        v[3] = Math.sqrt(s);
    }
}
