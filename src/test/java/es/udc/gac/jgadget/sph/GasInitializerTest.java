// SPDX-License-Identifier: GPL-3.0-or-later
// Derived from Gadget-2 (init.c: setup_smoothinglengths), (c) 2005 Volker Springel.
package es.udc.gac.jgadget.sph;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

import es.udc.gac.jgadget.comm.Communicator;
import es.udc.gac.jgadget.comm.SerialCommunicator;
import es.udc.gac.jgadget.comm.ThreadCommunicator;
import es.udc.gac.jgadget.config.Parameters;
import es.udc.gac.jgadget.gravity.Softening;
import es.udc.gac.jgadget.gravity.tree.Octree;
import es.udc.gac.jgadget.particles.Particles;
import es.udc.gac.jgadget.units.PhysicalConstants;
import es.udc.gac.jgadget.units.Units;
import java.lang.reflect.Proxy;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Set;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

class GasInitializerTest {

    @TempDir
    static Path tmp;

    private static Particles gasIcs;

    @BeforeAll
    static void load() throws Exception {
        gasIcs = GasSet.gasTestIcs(tmp);
    }

    /** A copy of {@code src} with room for {@code src.count()} particles. */
    private static Particles copy(Particles src) {
        int n = src.count();
        int nGas = src.gasCount();
        Particles p = Particles.allocate(n, Math.max(nGas, 1));
        p.setCounts(n, nGas);
        System.arraycopy(src.id(), 0, p.id(), 0, n);
        System.arraycopy(src.type(), 0, p.type(), 0, n);
        System.arraycopy(src.mass(), 0, p.mass(), 0, n);
        System.arraycopy(src.pos(), 0, p.pos(), 0, 3 * n);
        System.arraycopy(src.vel(), 0, p.vel(), 0, 3 * n);
        System.arraycopy(src.entropy(), 0, p.entropy(), 0, nGas);
        return p;
    }

    /**
     * 8 gas particles spanning [-0.5, 0.5]^3 plus one halo particle of mass 100 at (1.5, 1.5, 1.5), outside the gas
     * bounding box. The root cube comes from ALL the particles (C's domain_findExtent): side 2 * 1.001 = 2.002,
     * centre 0.5, so the gas sits in the root's octant 0 (a coordinate equal to the centre goes below it), a node of
     * side 1.001 and centre -0.0005. Inside that node: four gas particles in its octants 0, 1, 2 and 4, four in
     * distinct sub-octants of its octant 7 (node side 0.5005). From the gas alone the root would be side 1.001.
     */
    private static Particles eightGasPlusHalo() {
        double[][] pos = {
            {-0.5, -0.5, -0.5}, {0.5, -0.5, -0.5}, {-0.5, 0.5, -0.5}, {-0.5, -0.5, 0.5}, // root octants 0, 1, 2, 4
            {0.5, 0.5, 0.5}, {0.1, 0.1, 0.1}, {0.1, 0.5, 0.1}, {0.5, 0.1, 0.1}, // octant 7: sub-octants 7, 0, 2, 1
            {1.5, 1.5, 1.5}}; // halo, outside the gas bounding box
        double[] mass = {1, 1, 1, 1, 2, 1, 1, 1, 100};
        Particles p = Particles.allocate(9, 8);
        p.setCounts(9, 8);
        for (int i = 0; i < 9; i++) {
            p.id()[i] = i + 1;
            p.type()[i] = (byte) (i < 8 ? 0 : 1);
            p.mass()[i] = mass[i];
            for (int k = 0; k < 3; k++) {
                p.pos()[3 * i + k] = pos[i][k];
            }
        }
        return p;
    }

    /**
     * The first guess of h uses the gas-only tree (forcetree.c force_treebuild(N_gas)) on the root cube of all the
     * particles: the halo of mass 100 is not in any node mass but sets the root side (2.002, not the gas-only 1.001).
     * The gas node (root octant 0, side 1.001) holds mass 9, its octant 7 mass 5 (2 + 1 + 1 + 1), the root 9. With
     * DesNumNgb 0.3: a mass-1 particle of octant 7 stays in it (3 < 5); the mass-2 one climbs to the gas node
     * (6 > 5, 6 < 9); a corner particle has the gas node as father (3 < 9).
     */
    @Test
    void guessUsesGasOnlyTreeMasses() throws Exception {
        Parameters params = GasSet.params(0.3, 0.1);
        Particles p = eightGasPlusHalo();
        Softening softening = Softening.create(params);
        Octree tree = GasInitializer.gasTree(new SerialCommunicator(), null, params, softening, p, null);
        int root = tree.rootNode() - tree.firstNode();
        double rootLen = 2.0 * 1.001;
        assertEquals(9.0, tree.mass()[root], "root mass is gas only");
        assertEquals(rootLen, tree.len()[root], "root side from all the particles, not the gas only");
        GasInitializer.firstGuess(tree, p, 0.3);

        double gasLen = 0.5 * rootLen;
        double octLen = 0.25 * rootLen;
        double c = 3.0 / (4 * Math.PI);
        assertEquals(Math.pow(c * 0.3 * 1 / 9.0, 1.0 / 3) * gasLen, p.hsml()[0], 1e-15, "corner, father gas node");
        assertEquals(Math.pow(c * 0.3 * 2 / 9.0, 1.0 / 3) * gasLen, p.hsml()[4], 1e-15, "mass 2 climbs to gas node");
        assertEquals(Math.pow(c * 0.3 * 1 / 5.0, 1.0 / 3) * octLen, p.hsml()[5], 1e-15, "mass 1 stays in octant 7");

        // a target so large that no node is enough: the climb stops at the root, whose side is 2.002
        GasInitializer.firstGuess(tree, p, 10);
        assertEquals(Math.pow(c * 10 * 1 / 9.0, 1.0 / 3) * rootLen, p.hsml()[5], 1e-15, "root reached");
        assertEquals(Math.pow(c * 10 * 1 / 9.0, 1.0 / 3) * rootLen, p.hsml()[0], 1e-15, "corner reaches the root");
    }

    private static Particles runSerial(Parameters params, boolean comoving, double timeBegin,
            boolean entropyInsteadOfU, double[] uBefore) {
        Particles p = copy(gasIcs);
        System.arraycopy(p.entropy(), 0, uBefore, 0, p.gasCount());
        Softening softening = Softening.create(params);
        softening.update(timeBegin, comoving);
        GasInitializer.run(new SerialCommunicator(), null, params, Units.from(params), softening, p, comoving,
                timeBegin, entropyInsteadOfU, false, null, null);
        return p;
    }

    /** After the run every gas density is positive and the entropy holds A = (gamma-1) u / (rho/a^3)^(gamma-1). */
    @Test
    void afterRunEntropyIsAAndDensityPositive() throws Exception {
        Parameters params = GasSet.params(50, 2);
        for (double[] cfg : new double[][] {{0, 1.0, 1.0}, {1, 0.5, 0.125}}) {
            boolean comoving = cfg[0] != 0;
            double timeBegin = cfg[1];
            double a3 = cfg[2];
            double[] u = new double[gasIcs.gasCount()];
            Particles p = runSerial(params, comoving, timeBegin, false, u);
            assertEquals(gasIcs.gasCount(), p.gasCount());
            for (int i = 0; i < p.gasCount(); i++) {
                assertTrue(p.density()[i] > 0, "density of " + i);
                assertTrue(p.hsml()[i] > 0, "hsml of " + i);
                double want = PhysicalConstants.GAMMA_MINUS1 * u[i]
                        / Math.pow(p.density()[i] / a3, PhysicalConstants.GAMMA_MINUS1);
                assertEquals(want, p.entropy()[i], "entropy of " + i + " comoving=" + comoving);
            }
        }
    }

    @Test
    void entropyInsteadOfUSkipsConversion() throws Exception {
        Parameters params = GasSet.params(50, 2);
        double[] u = new double[gasIcs.gasCount()];
        Particles p = runSerial(params, false, 1.0, true, u);
        for (int i = 0; i < p.gasCount(); i++) {
            assertTrue(p.density()[i] > 0, "density of " + i);
            assertEquals(u[i], p.entropy()[i], "entropy of " + i);
        }
    }

    /** Collective calls on any rank, counted by a proxy. */
    private static Communicator counting(Communicator c, List<String> calls) {
        Set<String> local = Set.of("rank", "size", "wtime");
        return (Communicator) Proxy.newProxyInstance(Communicator.class.getClassLoader(),
                new Class<?>[] {Communicator.class}, (proxy, m, args) -> {
                    if (!local.contains(m.getName())) {
                        calls.add(m.getName());
                    }
                    try {
                        return m.invoke(c, args);
                    } catch (java.lang.reflect.InvocationTargetException e) {
                        throw e.getCause();
                    }
                });
    }

    /** Without gas on any rank only the global gas count is communicated; the particles are not touched. */
    @Test
    void noGasIsANoOp() throws Exception {
        Parameters params = GasSet.params(50, 2);
        List<List<String>> calls = ThreadCommunicator.map(2, c -> {
            Particles p = Particles.allocate(4, 1);
            p.setCounts(4, 0);
            for (int i = 0; i < 4; i++) {
                p.id()[i] = 4 * c.rank() + i + 1;
                p.type()[i] = 1;
                p.mass()[i] = 1;
                p.pos()[3 * i] = i;
            }
            double[] hsml = p.hsml().clone();
            List<String> log = new ArrayList<>();
            Softening softening = Softening.create(params);
            GasInitializer.run(counting(c, log), null, params, Units.from(params), softening, p, false, 0, false,
                    false, null, null);
            assertTrue(Arrays.equals(hsml, p.hsml()));
            return log;
        });
        for (List<String> l : calls) {
            assertEquals(List.of("allreduce"), l);
        }
    }

    /**
     * From a snapshot (init.c:122,202) the density iteration starts from the smoothing lengths of the file: those that
     * already give the wanted number of neighbours stay bit for bit, while the first guess leads to others. A comes
     * from the density computed now, not from the one of the file, here made wrong on purpose.
     */
    @Test
    void snapshotKeepsHsmlAndConvertsWithTheNewDensity() throws Exception {
        double[] u = new double[gasIcs.gasCount()];
        double[] converged = runSerial(GasSet.params(50, 0.5), false, 1.0, false, u).hsml();
        Parameters params = GasSet.params(50, 2);
        final int nGas = gasIcs.gasCount();
        for (double[] cfg : new double[][] {{0, 1.0, 1.0}, {1, 0.5, 0.125}}) {
            boolean comoving = cfg[0] != 0;
            for (boolean fromSnapshot : new boolean[] {true, false}) {
                Particles p = copy(gasIcs);
                double[] read = new double[nGas];
                for (int i = 0; i < nGas; i++) {
                    read[i] = 1.001 * converged[i];
                    p.hsml()[i] = read[i];
                    p.density()[i] = 1e3;
                }
                Softening softening = Softening.create(params);
                softening.update(cfg[1], comoving);
                GasInitializer.run(new SerialCommunicator(), null, params, Units.from(params), softening, p, comoving,
                        cfg[1], false, fromSnapshot, null, null);
                int same = 0;
                for (int i = 0; i < nGas; i++) {
                    same += p.hsml()[i] == read[i] ? 1 : 0;
                    assertTrue(p.density()[i] > 0 && p.density()[i] != 1e3, "density of " + i);
                    double want = PhysicalConstants.GAMMA_MINUS1 * u[i]
                            / Math.pow(p.density()[i] / cfg[2], PhysicalConstants.GAMMA_MINUS1);
                    assertEquals(want, p.entropy()[i], "entropy of " + i + " comoving=" + comoving);
                }
                assertEquals(fromSnapshot ? nGas : 0, same, "unchanged hsml, fromSnapshot=" + fromSnapshot);
            }
        }
    }
}
