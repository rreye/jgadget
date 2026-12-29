// SPDX-License-Identifier: GPL-3.0-or-later
package es.udc.gac.jgadget.sph;

import es.udc.gac.jgadget.TestResources;
import es.udc.gac.jgadget.app.GasTestIcs;
import es.udc.gac.jgadget.comm.Communicator;
import es.udc.gac.jgadget.config.Param;
import es.udc.gac.jgadget.config.ParameterFile;
import es.udc.gac.jgadget.config.Parameters;
import es.udc.gac.jgadget.domain.DomainDecomposition;
import es.udc.gac.jgadget.domain.TestDistributions;
import es.udc.gac.jgadget.gravity.Softening;
import es.udc.gac.jgadget.gravity.tree.Octree;
import es.udc.gac.jgadget.gravity.tree.TopLevel;
import es.udc.gac.jgadget.gravity.tree.TreeSync;
import es.udc.gac.jgadget.io.IcLoader;
import es.udc.gac.jgadget.particles.Particles;
import java.nio.file.Path;
import java.util.HashMap;
import java.util.Map;
import java.util.Random;

/**
 * A particle set with gas decomposed over the ranks of a communicator, with this rank's tree built below its top
 * level and the pseudo particles synchronised: the state {@code density()} starts from. {@code sync} serves the
 * {@code force_update_hmax} after the density. Shared by the density and hydro tests.
 */
record GasSet(Particles p, Octree tree, DomainDecomposition domain, TreeSync sync) {

    static final double ALLOC_FACTOR = 1.5;

    /** Field order of {@link #fields}. */
    static final String[] FIELD_NAMES = {"density", "hsml", "numNgb", "divVel", "curlVel", "dhsmlDensityFactor",
        "pressure"};

    /**
     * galaxy.param with non-zero gas softening (coincident gas allowed in the tree), room for all the gas on one rank,
     * a 4 MB buffer and the given neighbour target.
     */
    static Parameters params(double desNumNgb, double maxDev) throws Exception {
        return ParameterFile.parse(TestResources.path("params/galaxy.param"))
                .withOverride(Param.SofteningGas, GasTestIcs.SOFTENING)
                .withOverride(Param.SofteningGasMaxPhys, GasTestIcs.SOFTENING)
                .withOverride(Param.SofteningHalo, GasTestIcs.SOFTENING)
                .withOverride(Param.SofteningHaloMaxPhys, GasTestIcs.SOFTENING)
                .withOverride(Param.PartAllocFactor, "6")
                .withOverride(Param.BufferSize, "4")
                .withOverride(Param.DesNumNgb, Double.toString(desNumNgb))
                .withOverride(Param.MaxNumNgbDeviation, Double.toString(maxDev));
    }

    /** The synthetic gas + halo set of {@link GasTestIcs} (gas first). */
    static Particles gasTestIcs(Path dir) throws Exception {
        Path ic = GasTestIcs.write(dir);
        return IcLoader.load(GasTestIcs.params(ic)).particles();
    }

    /** The 1472 gas particles of gassphere. */
    static Particles gassphere() throws Exception {
        Parameters gp = params(50, 1).withOverride(Param.InitCondFile,
                TestResources.path("ics/gassphere_littleendian.dat").toString());
        return IcLoader.load(gp).particles();
    }

    /** {@code nGas} gas particles in a ball of radius {@code r} around {@code center}, then halo in [0,1]^3. */
    static Particles clumpAndHalo(int nGas, double[] center, double r, int nHalo, long seed) {
        Particles p = Particles.allocate(nGas + nHalo, nGas);
        p.setCounts(nGas + nHalo, nGas);
        Random rnd = new Random(seed);
        for (int i = 0; i < nGas + nHalo; i++) {
            p.id()[i] = i + 1;
            p.type()[i] = (byte) (i < nGas ? 0 : 1);
            p.mass()[i] = i < nGas ? 1.0e-3 * (1 + 0.1 * rnd.nextDouble()) : 2.0e-3;
            for (int k = 0; k < 3; k++) {
                p.vel()[3 * i + k] = 0.1 * rnd.nextGaussian();
            }
            if (i < nGas) {
                double x;
                double y;
                double z;
                do {
                    x = 2 * rnd.nextDouble() - 1;
                    y = 2 * rnd.nextDouble() - 1;
                    z = 2 * rnd.nextDouble() - 1;
                } while (x * x + y * y + z * z > 1);
                p.pos()[3 * i] = center[0] + r * x;
                p.pos()[3 * i + 1] = center[1] + r * y;
                p.pos()[3 * i + 2] = center[2] + r * z;
                p.entropy()[i] = 1 + 0.01 * p.id()[i];
            } else {
                for (int k = 0; k < 3; k++) {
                    p.pos()[3 * i + k] = rnd.nextDouble();
                }
            }
        }
        return p;
    }

    /**
     * {@code nGas} gas particles in a cube of side 4 around {@code (centre, centre, centre)}, wrapped into a box of
     * 100, so that {@code centre = 0} straddles the three boundaries. All coordinates are multiples of 2^-10, so the
     * separations are the same bit for bit for any such centre.
     */
    static Particles cube(int nGas, double centre, long seed) {
        Particles p = Particles.allocate(nGas, nGas);
        p.setCounts(nGas, nGas);
        Random rnd = new Random(seed);
        for (int i = 0; i < nGas; i++) {
            p.id()[i] = i + 1;
            p.type()[i] = 0;
            p.mass()[i] = 1.0e-3 * (1 + 0.1 * rnd.nextDouble());
            p.entropy()[i] = 1 + 0.01 * p.id()[i];
            for (int k = 0; k < 3; k++) {
                double x = centre + (rnd.nextInt(4096) - 2048) / 1024.0;
                p.pos()[3 * i + k] = x < 0 ? x + 100 : x;
            }
        }
        return p;
    }

    /**
     * Splits {@code all} (gas first) as read_ic does (per kind, contiguous chunks, the first {@code n % np} ranks get
     * one more), decomposes collectively, builds this rank's tree and exchanges the top-leaf moments. Then every local
     * gas particle gets {@code hsml = h0}, {@code tiBegStep = tiEndStep = 0} and
     * {@code velPred = vel + (0.5x - y, x + 0.5y, 0.5z)} (non-zero divergence and curl). Collective.
     */
    static GasSet build(Communicator c, Parameters params, Particles all, double h0) {
        int np = c.size();
        int r = c.rank();
        int nGas = all.gasCount();
        int n = all.count();
        int[] gasChunk = chunk(nGas, r, np);
        int[] restChunk = chunk(n - nGas, r, np);
        int[] idx = new int[gasChunk[1] + restChunk[1]];
        int k = 0;
        for (int i = 0; i < gasChunk[1]; i++) {
            idx[k++] = gasChunk[0] + i;
        }
        for (int i = 0; i < restChunk[1]; i++) {
            idx[k++] = nGas + restChunk[0] + i;
        }
        double factor = params.getDouble(Param.PartAllocFactor);
        Particles p = TestDistributions.subsetWithGas(all, idx, Particles.maxPart(factor, n, np),
                Particles.maxPart(factor, Math.max(nGas, 1), np));
        DomainDecomposition d = new DomainDecomposition(c, params, n, nGas, null);
        d.decompose(p);
        Softening softening = Softening.create(params);
        TopLevel top = TopLevel.of(d.extent(), d.topTree(), d.split(), r);
        Octree t = Octree.build(p, softening, p.count(), ALLOC_FACTOR, top);
        TreeSync sync = new TreeSync(c, t, top, softening);
        sync.updatePseudoParticles();
        for (int i = 0; i < p.count(); i++) {
            p.tiBegStep()[i] = 0;
            p.tiEndStep()[i] = 0;
        }
        for (int i = 0; i < p.gasCount(); i++) {
            double x = p.pos()[3 * i];
            double y = p.pos()[3 * i + 1];
            double z = p.pos()[3 * i + 2];
            p.velPred()[3 * i] = p.vel()[3 * i] + 0.5 * x - y;
            p.velPred()[3 * i + 1] = p.vel()[3 * i + 1] + x + 0.5 * y;
            p.velPred()[3 * i + 2] = p.vel()[3 * i + 2] + 0.5 * z;
            p.hsml()[i] = h0;
        }
        return new GasSet(p, t, d, sync);
    }

    /** {start, count} of rank {@code r}'s chunk of {@code n} items. */
    private static int[] chunk(int n, int r, int np) {
        int lo = 0;
        for (int q = 0; q < r; q++) {
            lo += n / np + (q < n % np ? 1 : 0);
        }
        return new int[] {lo, n / np + (r < n % np ? 1 : 0)};
    }

    /** The density outputs of the local gas by ID, in {@link #FIELD_NAMES} order. */
    static Map<Integer, double[]> fields(Particles p) {
        Map<Integer, double[]> out = new HashMap<>();
        for (int i = 0; i < p.gasCount(); i++) {
            out.put(p.id()[i], new double[] {p.density()[i], p.hsml()[i], p.numNgb()[i], p.divVel()[i],
                p.curlVel()[i], p.dhsmlDensityFactor()[i], p.pressure()[i]});
        }
        return out;
    }
}
