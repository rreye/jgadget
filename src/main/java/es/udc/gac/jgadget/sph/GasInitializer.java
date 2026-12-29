// SPDX-License-Identifier: GPL-3.0-or-later
// Derived from Gadget-2 (init.c: setup_smoothinglengths), (c) 2005 Volker Springel.
package es.udc.gac.jgadget.sph;

import static es.udc.gac.jgadget.units.PhysicalConstants.GAMMA_MINUS1;

import es.udc.gac.jgadget.comm.Communicator;
import es.udc.gac.jgadget.comm.ReduceOp;
import es.udc.gac.jgadget.config.Param;
import es.udc.gac.jgadget.config.Parameters;
import es.udc.gac.jgadget.cosmology.Timeline;
import es.udc.gac.jgadget.domain.DomainDecomposition;
import es.udc.gac.jgadget.gravity.Softening;
import es.udc.gac.jgadget.gravity.tree.Octree;
import es.udc.gac.jgadget.gravity.tree.TopLevel;
import es.udc.gac.jgadget.gravity.tree.TreeSync;
import es.udc.gac.jgadget.particles.Particles;
import es.udc.gac.jgadget.timing.CpuTimers;
import es.udc.gac.jgadget.units.Units;
import java.io.PrintStream;

/**
 * The gas part of Gadget-2's {@code init()} after the start-up domain decomposition (init.c:139-154), from
 * initial conditions ({@code RestartFlag == 0}) or from a snapshot ({@code RestartFlag == 2}): the gas-only tree
 * ({@code ngb_treebuild}, i.e. {@code force_treebuild(N_gas)}), the first guess of the smoothing lengths and the
 * density iteration ({@code setup_smoothinglengths}), and the conversion of the internal energy read from the file into
 * the entropic function {@code A}. From a snapshot the density iteration starts from the smoothing lengths of the file
 * instead of the first guess; the rest is the same.
 *
 * <p>After {@link #run}, {@code entropy} holds {@code A} (unless the file already held it) and {@code density},
 * {@code hsml} and the other density outputs are those of the first {@code density()} call (the density of a snapshot
 * is not used). As in C, {@code pressure} keeps the value computed by that call from the internal energy
 * (a stale value, overwritten by the step-0 density before the hydrodynamics uses it).
 *
 * <p>{@code pow} is {@link Math#pow}, as in the rest of the port.
 */
public final class GasInitializer {

    private GasInitializer() {
    }

    /**
     * Initialises the gas of the local particles, gas first, after the start-up decomposition. Collective: every
     * rank calls it. Does nothing beyond one global count if no rank has gas.
     *
     * @param domain            the decomposition of a parallel run, {@code null} on a single process without one
     *                          (the root cube then encloses all the local particles, as C's {@code DomainLen})
     * @param units             the unit system (not used: the gas start-up needs no unit conversion)
     * @param softening         the softening table, already updated to {@code timeBegin}
     * @param comoving          {@code ComovingIntegrationOn}
     * @param timeBegin         {@code All.Time} at start-up; {@code a^3 = timeBegin^3} in comoving runs
     * @param entropyInsteadOfU {@code header.flag_entropy_instead_u != 0}: the file already holds {@code A}
     * @param fromSnapshot      {@code RestartFlag == 2}: {@code hsml} holds the smoothing lengths to start from
     * @param timers            passed to the {@link TreeSync} of the gas-only tree; the density call itself is not
     *                          timed (C's {@code setup_smoothinglengths} does not charge {@code CPU_Hydro}); may be
     *                          null
     * @param log               receives the {@code ngb iteration} lines; used on rank 0 only; may be null
     * @throws IllegalStateException on every rank, if the density iteration fails (see {@link Density#compute})
     */
    public static void run(Communicator c, DomainDecomposition domain, Parameters params, Units units,
            Softening softening, Particles p, boolean comoving, double timeBegin, boolean entropyInsteadOfU,
            boolean fromSnapshot, CpuTimers timers, PrintStream log) {
        long[] gas = {p.gasCount()};
        long[] totGas = new long[1];
        c.allreduce(gas, totGas, 1, ReduceOp.SUM);
        if (totGas[0] == 0) {
            return;
        }

        // init.c:139 ngb_treebuild(): a tree of the gas particles only
        Octree tree = gasTree(c, domain, params, softening, p, timers);

        // init.c:198-229 setup_smoothinglengths(): the first guess only with RestartFlag == 0
        if (!fromSnapshot) {
            firstGuess(tree, p, params.getDouble(Param.DesNumNgb));
        }
        double timebaseInterval = Timeline.create(comoving, timeBegin, params.getDouble(Param.TimeMax))
                .timebaseInterval();
        new Density(c, params, p, () -> softening.minGasHsml(params), null, c.rank() == 0 ? log : null)
                .compute(tree, 0, timebaseInterval);

        // init.c:150-154: u -> A
        if (!entropyInsteadOfU) {
            double a3 = comoving ? timeBegin * timeBegin * timeBegin : 1;
            final int nGas = p.gasCount();
            final double[] entropy = p.entropy();
            final double[] density = p.density();
            for (int i = 0; i < nGas; i++) {
                entropy[i] = GAMMA_MINUS1 * entropy[i] / Math.pow(density[i] / a3, GAMMA_MINUS1);
            }
        }
    }

    /**
     * {@code force_treebuild(N_gas)} (forcetree.c:61-72): this rank's tree of the gas particles below the top level
     * of the decomposition (or a single leaf enclosing all local particles), with the top-leaf moments exchanged
     * ({@code force_update_pseudoparticles}). Collective.
     */
    static Octree gasTree(Communicator c, DomainDecomposition domain, Parameters params, Softening softening,
            Particles p, CpuTimers timers) {
        TopLevel top = domain == null ? TopLevel.single(p, p.count())
                : TopLevel.of(domain.extent(), domain.topTree(), domain.split(), c.rank());
        Octree tree = Octree.build(p, softening, p.gasCount(), params.getDouble(Param.TreeAllocFactor), top);
        new TreeSync(c, tree, top, softening, timers).updatePseudoParticles();
        return tree;
    }

    /**
     * The first guess of {@code setup_smoothinglengths} (init.c:207-224): from the parent node of each gas particle,
     * climb until the node holds at least {@code 10 * DesNumNgb} times the particle mass (or the root is reached),
     * then {@code hsml = (3/(4 pi) * DesNumNgb * mass / nodeMass)^(1/3) * nodeLen}.
     */
    static void firstGuess(Octree tree, Particles p, double desNumNgb) {
        final int base = tree.firstNode();
        final int[] particleFather = tree.particleFather();
        final int[] father = tree.father();
        final double[] nodeMass = tree.mass();
        final double[] len = tree.len();
        final double[] mass = p.mass();
        final double[] hsml = p.hsml();
        final int nGas = p.gasCount();
        for (int i = 0; i < nGas; i++) {
            int no = particleFather[i];
            while (10 * desNumNgb * mass[i] > nodeMass[no - base]) {
                int up = father[no - base];
                if (up < 0) {
                    break;
                }
                no = up;
            }
            hsml[i] = Math.pow(3.0 / (4 * Math.PI) * desNumNgb * mass[i] / nodeMass[no - base], 1.0 / 3)
                    * len[no - base];
        }
    }
}
