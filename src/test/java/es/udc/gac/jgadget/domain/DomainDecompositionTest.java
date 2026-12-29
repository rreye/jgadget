// SPDX-License-Identifier: GPL-3.0-or-later
package es.udc.gac.jgadget.domain;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import es.udc.gac.jgadget.TestResources;
import es.udc.gac.jgadget.comm.Communicator;
import es.udc.gac.jgadget.comm.SerialCommunicator;
import es.udc.gac.jgadget.comm.ThreadCommunicator;
import es.udc.gac.jgadget.config.Param;
import es.udc.gac.jgadget.config.ParameterFile;
import es.udc.gac.jgadget.config.Parameters;
import es.udc.gac.jgadget.io.IcLoader;
import es.udc.gac.jgadget.io.LoadedIcs;
import es.udc.gac.jgadget.particles.Particles;
import es.udc.gac.jgadget.timing.CpuTimers;
import java.io.ByteArrayInputStream;
import java.io.ByteArrayOutputStream;
import java.io.DataInputStream;
import java.io.DataOutputStream;
import java.io.IOException;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Random;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Test;

class DomainDecompositionTest {

    private static Parameters params;
    private static LoadedIcs ics;

    @BeforeAll
    static void load() throws Exception {
        params = ParameterFile.parse(TestResources.path("params/galaxy.param"))
                .withOverride(Param.InitCondFile, TestResources.path("ics/galaxy_littleendian.dat").toString());
        ics = IcLoader.load(params);
    }

    /** State of one rank after {@code decompose}. */
    private record RankState(DomainDecomposition d, Particles p) {
        int[] ids() {
            return Arrays.copyOf(p.id(), p.count());
        }

        long[] keys() {
            return Arrays.copyOf(d.keys(), p.count());
        }
    }

    private static long totalGalaxy() {
        return ics.particles().count();
    }

    /** Galaxy IC distributed as Gadget-2's read_ic does, one decomposition, PartAllocFactor = 1.5. */
    private static List<RankState> galaxy(int np) {
        long tot = totalGalaxy();
        return ThreadCommunicator.map(np, c -> {
            Particles p = TestDistributions.subset(ics.particles(), TestDistributions.cStyle(ics, c.rank(), np),
                    Particles.maxPart(1.5, tot, np));
            DomainDecomposition d = new DomainDecomposition(c, params, tot);
            d.decompose(p);
            return new RankState(d, p);
        });
    }

    /**
     * Invariants after a decomposition: keys aligned with the particles and sorted; every particle on the rank that
     * owns its leaf, inside the rank's leaf segment; segments contiguous and covering every leaf; listNumPart equal to
     * the real counts; the union of IDs equal to {@code expectedIds} (no particle lost or duplicated).
     */
    private static void assertConsistent(List<RankState> st, int[] expectedIds) {
        int np = st.size();
        DomainDecomposition d0 = st.get(0).d;
        int nLeaves = d0.topTree().numLeaves();
        int[] start = d0.split().startList();
        int[] end = d0.split().endList();
        assertEquals(np, start.length);
        assertEquals(0, start[0]);
        assertEquals(nLeaves - 1, end[np - 1]);
        for (int r = 0; r + 1 < np; r++) {
            assertEquals(end[r] + 1, start[r + 1], "segments of ranks " + r + " and " + (r + 1) + " not contiguous");
        }
        List<Integer> all = new ArrayList<>();
        for (int r = 0; r < np; r++) {
            RankState s = st.get(r);
            assertArrayEquals(start, s.d.split().startList(), "split differs on rank " + r);
            assertArrayEquals(end, s.d.split().endList(), "split differs on rank " + r);
            assertEquals(nLeaves, s.d.topTree().numLeaves());
            assertEquals(d0.stats(), s.d.stats(), "stats differ on rank " + r);
            long[] keys = s.d.keys();
            for (int i = 0; i < s.p.count(); i++) {
                assertEquals(s.d.extent().keyOf(s.p.pos(), i), keys[i], "key not aligned on rank " + r + " at " + i);
                if (i > 0) {
                    assertTrue(keys[i - 1] <= keys[i], "keys not sorted on rank " + r + " at " + i);
                }
                int leaf = s.d.topTree().leafOf(keys[i]);
                assertEquals(r, s.d.split().leafTask()[leaf], "rank " + r + " holds a particle of another rank");
                assertTrue(leaf >= start[r] && leaf <= end[r], "leaf " + leaf + " outside segment of rank " + r);
                all.add(s.p.id()[i]);
            }
            int[] real = new int[np];
            for (int q = 0; q < np; q++) {
                real[q] = st.get(q).p.count();
            }
            assertArrayEquals(real, s.d.listNumPart(), "listNumPart on rank " + r);
        }
        int[] got = all.stream().mapToInt(Integer::intValue).sorted().toArray();
        int[] want = expectedIds.clone();
        Arrays.sort(want);
        assertArrayEquals(want, got, "particles lost or duplicated");
    }

    private static int[] concatIds(List<RankState> st) {
        return st.stream().flatMapToInt(s -> Arrays.stream(s.ids())).toArray();
    }

    private static long[] concatKeys(List<RankState> st) {
        return st.stream().flatMapToLong(s -> Arrays.stream(s.keys())).toArray();
    }

    /** Positions for a box of side 100: below, at, far above, at the lower bound, inside, and a tiny negative. */
    private static final double[] RAW = {-1, 100, 250, 0, 99.5, -1e-20};

    /** The image of each {@link #RAW} value in [0, 100); -1e-20 + 100 rounds to 100 and then wraps to 0. */
    private static final double[] WRAPPED = {99, 0, 50, 0, 99.5, 0};

    /** Coordinate k of particle i is entry (i + 2k) of the table, so that every axis sees every case. */
    private static double coordinate(double[] table, int i, int k) {
        return table[(i + 2 * k) % table.length];
    }

    /** Decomposes {@code RAW.length} particles with box side 100 and the given periodic flag, on one rank. */
    private static RankState decomposeBox(String periodic) {
        Parameters box = params.withOverride(Param.PeriodicBoundariesOn, periodic)
                .withOverride(Param.BoxSize, "100");
        int n = RAW.length;
        return ThreadCommunicator.map(1, c -> {
            Particles p = Particles.allocate(Particles.maxPart(1.5, n, 1), 0);
            p.setCounts(n, 0);
            for (int i = 0; i < n; i++) {
                for (int k = 0; k < 3; k++) {
                    p.pos()[3 * i + k] = coordinate(RAW, i, k);
                }
                p.mass()[i] = 1;
                p.id()[i] = i;
                p.type()[i] = 1;
                p.gravCost()[i] = 1;
            }
            DomainDecomposition d = new DomainDecomposition(c, box, n);
            d.decompose(p);
            return new RankState(d, p);
        }).get(0);
    }

    private static void assertPositionsById(double[] table, RankState s) {
        for (int i = 0; i < RAW.length; i++) {
            int id = s.p.id()[i];
            for (int k = 0; k < 3; k++) {
                assertEquals(coordinate(table, id, k), s.p.pos()[3 * i + k], "particle " + id + " axis " + k);
            }
        }
    }

    @Test
    void wrapsPositionsIntoPeriodicBox() {
        RankState s = decomposeBox("1");
        assertPositionsById(WRAPPED, s);
        // the wrap comes before the extent and the keys
        assertEquals(99.5 * 1.001, s.d.extent().len(), 1e-9);
        for (int i = 0; i < RAW.length; i++) {
            assertEquals(s.d.extent().keyOf(s.p.pos(), i), s.d.keys()[i], "key of particle at " + i);
        }
    }

    @Test
    void doesNotWrapWithoutPeriodic() {
        assertPositionsById(RAW, decomposeBox("0"));
    }

    @Test
    void globalOrderIsKeyOrderForEveryNp() {
        List<RankState> one = galaxy(1);
        int[] ref = concatIds(one);
        long[] refKeys = concatKeys(one);
        assertEquals(totalGalaxy(), ref.length);
        for (int i = 1; i < refKeys.length; i++) {
            // strictly increasing: the keys are unique in galaxy, so the global order does not depend on ties
            assertTrue(refKeys[i - 1] < refKeys[i], "galaxy keys are not unique at " + i);
        }
        for (int np : new int[] {2, 3, 4, 8}) {
            List<RankState> st = galaxy(np);
            assertArrayEquals(refKeys, concatKeys(st), "np=" + np);
            assertArrayEquals(ref, concatIds(st), "np=" + np);
        }
    }

    @Test
    void ownershipAndSegmentsAreConsistent() {
        int[] ids = Arrays.copyOf(ics.particles().id(), ics.particles().count());
        for (int np : new int[] {1, 2, 3, 4, 8}) {
            assertConsistent(galaxy(np), ids);
        }
    }

    @Test
    void np1HasLeaves176() {
        DomainDecomposition d = galaxy(1).get(0).d;
        assertEquals(176, d.stats().numTopLeaves());
        assertEquals(1.0, d.stats().workLoadBalance());
        assertEquals(1.0, d.stats().memoryBalance());
        assertEquals(0, d.exchanged().length);
        // np1/stdout.log lines 44-47
        assertEquals("domain decomposition... \n"
                + "NTopleaves= 176\n"
                + "work-load balance=1   memory-balance=1\n"
                + "domain decomposition done. \n", d.statsMessage());
    }

    @Test
    void np4FirstDecompositionHas428Leaves() {
        List<RankState> st = galaxy(4);
        DomainDecomposition d = st.get(0).d;
        assertEquals(428, d.stats().numTopLeaves());
        assertEquals(1.01013, d.stats().workLoadBalance(), 1e-5);
        assertEquals(1.01013, d.stats().memoryBalance(), 1e-5);
        // every particle has work 2.0 at the first decomposition, so both ratios coincide
        assertEquals(d.stats().memoryBalance(), d.stats().workLoadBalance(), 1e-12);
        assertArrayEquals(new long[] {45989}, d.exchanged(), "exchange of 0000045989 particles (C np4 log)");
        // np4/stdout.log lines 42-46
        assertEquals("domain decomposition... \n"
                + "NTopleaves= 428\n"
                + "work-load balance=1.01013   memory-balance=1.01013\n"
                + "exchange of 0000045989 particles\n"
                + "domain decomposition done. \n", d.statsMessage());
    }

    /** Five particles at random points, all initially on rank 0. */
    private static List<RankState> small(int np, Parameters prm) {
        int n = 5;
        Random rnd = new Random(42);
        double[] pos = new double[3 * n];
        for (int i = 0; i < pos.length; i++) {
            pos[i] = rnd.nextDouble();
        }
        return ThreadCommunicator.map(np, c -> {
            DomainDecomposition d = new DomainDecomposition(c, prm, n);
            Particles p = Particles.allocate(Particles.maxPart(prm.getDouble(Param.PartAllocFactor), n, np), 0);
            if (c.rank() == 0) {
                p.setCounts(n, 0);
                System.arraycopy(pos, 0, p.pos(), 0, pos.length);
                for (int i = 0; i < n; i++) {
                    p.id()[i] = 100 + i;
                    p.type()[i] = 1;
                    p.gravCost()[i] = 1;
                }
            }
            d.decompose(p);
            return new RankState(d, p);
        });
    }

    @Test
    void smallNWithManyRanks() {
        // C's MaxPart = PartAllocFactor * (5 / np); with 1.5 it is 1 (maxload 0) for np 3 and 4, so no
        // decomposition fits. A factor 6 allows any leaf (at most 5 particles) on one rank: maxload = 5.
        Parameters prm = params.withOverride(Param.PartAllocFactor, "6");
        for (int np : new int[] {3, 4}) {
            assertConsistent(small(np, prm), new int[] {100, 101, 102, 103, 104});
        }
        // np = 8: 5 / 8 == 0, so MaxPart is 0 whatever the factor; C cannot run this either.
        ThreadCommunicator.run(8, c -> {
            IllegalArgumentException e = assertThrows(IllegalArgumentException.class,
                    () -> new DomainDecomposition(c, prm, 5));
            assertTrue(e.getMessage().contains("PartAllocFactor"), e.getMessage());
        });
    }

    @Test
    void decomposeTwiceKeepsParticles() {
        int np = 4;
        long tot = totalGalaxy();
        int[] ids = Arrays.copyOf(ics.particles().id(), ics.particles().count());
        List<RankState> second = ThreadCommunicator.map(np, c -> {
            Particles p = TestDistributions.subset(ics.particles(), TestDistributions.cStyle(ics, c.rank(), np),
                    Particles.maxPart(1.5, tot, np));
            DomainDecomposition d = new DomainDecomposition(c, params, tot);
            d.decompose(p);
            int[] start = d.split().startList().clone();
            long[] moved = d.exchanged();
            // a spatially non-uniform cost (expensive half-space x > 0): the second split must differ and move
            // particles
            for (int i = 0; i < p.count(); i++) {
                p.gravCost()[i] = p.pos()[3 * i] > 0 ? 5 : 1;
            }
            d.decompose(p);
            assertTrue(moved.length == 1 && moved[0] > 0);
            assertNotEquals(Arrays.toString(start), Arrays.toString(d.split().startList()),
                    "changed costs must change the split");
            assertTrue(d.exchanged().length > 0, "the second decomposition must move particles");
            return new RankState(d, p);
        });
        assertConsistent(second, ids);
    }

    @Test
    void coincidentParticlesSurvive() {
        int n = 1000;
        int np = 2;
        // all particles fall into one leaf, which one rank must hold: maxload = 0.98 * MaxPart >= 1000
        Parameters prm = params.withOverride(Param.PartAllocFactor, "2.5");
        List<RankState> st = ThreadCommunicator.map(np, c -> {
            DomainDecomposition d = new DomainDecomposition(c, prm, n);
            Particles p = Particles.allocate(Particles.maxPart(2.5, n, np), 0);
            p.setCounts(n / np, 0);
            for (int i = 0; i < n / np; i++) {
                p.pos()[3 * i] = 1.5;
                p.pos()[3 * i + 1] = -2.0;
                p.pos()[3 * i + 2] = 0.25;
                p.id()[i] = c.rank() * (n / np) + i;
                p.type()[i] = 1;
                p.gravCost()[i] = 1;
            }
            d.decompose(p);
            return new RankState(d, p);
        });
        int[] ids = new int[n];
        for (int i = 0; i < n; i++) {
            ids[i] = i;
        }
        assertConsistent(st, ids);
        assertEquals(n, st.get(0).p.count() + st.get(1).p.count());
    }

    /** lcdm_gas (32768 gas + 32768 halo) at np = 1: the whole C-style read on one rank. */
    @Test
    void decomposesGasAndKeepsGasFirstAtNp1() throws Exception {
        Parameters gp = ParameterFile.parse(TestResources.path("params/lcdm_gas.param"))
                .withOverride(Param.InitCondFile, TestResources.path("ics/lcdm_gas_littleendian.dat").toString())
                .withOverride(Param.OutputListFilename,
                        TestResources.path("params/outputs_lcdm_gas.txt").toString());
        LoadedIcs g = IcLoader.load(gp);
        long tot = g.totNumPart();
        long totGas = g.totNumGas();
        assertEquals(32768, totGas);
        double factor = gp.getDouble(Param.PartAllocFactor);
        RankState s = ThreadCommunicator.map(1, c -> {
            Particles p = TestDistributions.subsetWithGas(g.particles(), TestDistributions.cStyle(g, 0, 1),
                    Particles.maxPart(factor, tot, 1), Particles.maxPart(factor, totGas, 1));
            for (int i = 0; i < p.gasCount(); i++) {
                p.entropy()[i] = 1000.0 + p.id()[i]; // tags the SphP data of every gas particle
            }
            DomainDecomposition d = new DomainDecomposition(c, gp, tot, totGas, null);
            d.decompose(p);
            return new RankState(d, p);
        }).get(0);

        Particles p = s.p;
        DomainDecomposition d = s.d;
        assertEquals(Particles.maxPart(factor, totGas, 1), d.maxPartSph());
        assertEquals(totGas, p.gasCount());
        assertEquals(tot, p.count());
        assertArrayEquals(new int[] {(int) totGas}, d.listNumGas());
        assertArrayEquals(new int[] {(int) tot}, d.listNumPart());
        assertArrayEquals(new long[] {totGas}, d.split().loadSph());
        assertEquals(0, d.exchanged().length);
        long[] keys = d.keys();
        for (int i = 0; i < p.count(); i++) {
            boolean gas = i < p.gasCount();
            assertEquals(gas, p.type()[i] == 0, "type of particle " + i);
            if (gas) {
                assertEquals(1000.0 + p.id()[i], p.entropy()[i], "SphP did not move with P at " + i);
            }
            assertEquals(d.extent().keyOf(p.pos(), i), keys[i], "key not aligned at " + i);
            if (i > 0 && i != p.gasCount()) {
                assertTrue(keys[i - 1] <= keys[i], "keys not sorted within the block at " + i);
            }
        }
        int[] want = Arrays.copyOf(g.particles().id(), g.particles().count());
        Arrays.sort(want);
        int[] got = Arrays.copyOf(p.id(), p.count());
        Arrays.sort(got);
        assertArrayEquals(want, got, "particles lost or duplicated");
    }

    @Test
    void rejectsGasTotalMismatchOnEveryRank() {
        // rank 0 holds 1 gas particle, rank 1 none (a rank with zero gas); declared total 4. MaxPartSph =
        // (int) (1.5 * (4 / 2)) = 3 and the stores hold 3 gas, so only the sum check can fire, on both ranks.
        ThreadCommunicator.run(2, c -> {
            DomainDecomposition d = new DomainDecomposition(c, params, 8, 4, null);
            assertEquals(3, d.maxPartSph());
            Particles p = Particles.allocate(Particles.maxPart(1.5, 8, 2), 3);
            p.setCounts(4, c.rank() == 0 ? 1 : 0);
            IllegalArgumentException e = assertThrows(IllegalArgumentException.class, () -> d.decompose(p));
            assertTrue(e.getMessage().contains("totNumGas=4"), e.getMessage());
        });
    }

    @Test
    void gasFreeDriverRejectsGas() {
        // the constructors without a gas count declare totNumGas = 0 (MaxPartSph = 0): gas on rank 1 trips the per-rank
        // check listGas > MaxPartSph first, and the failure is collective, so both ranks throw
        ThreadCommunicator.run(2, c -> {
            DomainDecomposition d = new DomainDecomposition(c, params, 4);
            assertEquals(0, d.maxPartSph());
            Particles p = Particles.allocate(Particles.maxPart(1.5, 4, 2), 1);
            p.setCounts(2, c.rank() == 1 ? 1 : 0);
            p.pos()[3] = 1.0;
            IllegalArgumentException e = assertThrows(IllegalArgumentException.class, () -> d.decompose(p));
            assertTrue(e.getMessage().contains("more than MaxPartSph=0"), e.getMessage());
        });
    }

    @Test
    void rejectsSphStoreSmallerThanMaxPartSph() {
        ThreadCommunicator.run(2, c -> {
            DomainDecomposition d = new DomainDecomposition(c, params, 8, 4, null);
            // rank 1's gas store is too small for MaxPartSph = 3; both ranks must throw
            Particles p = Particles.allocate(Particles.maxPart(1.5, 8, 2), c.rank() == 1 ? 2 : 3);
            p.setCounts(4, 2);
            IllegalArgumentException e = assertThrows(IllegalArgumentException.class, () -> d.decompose(p));
            assertTrue(e.getMessage().contains("MaxPartSph=3"), e.getMessage());
        });
    }

    @Test
    void rejectsMoreGasThanMaxPartSph() {
        ThreadCommunicator.run(2, c -> {
            DomainDecomposition d = new DomainDecomposition(c, params, 8, 4, null);
            // rank 0 holds 4 gas (store large enough), MaxPartSph is 3; both ranks must throw
            Particles p = Particles.allocate(Particles.maxPart(1.5, 8, 2), 6);
            p.setCounts(4, c.rank() == 0 ? 4 : 0);
            IllegalArgumentException e = assertThrows(IllegalArgumentException.class, () -> d.decompose(p));
            assertTrue(e.getMessage().contains("gas particles, more than MaxPartSph=3"), e.getMessage());
        });
    }

    @Test
    void rejectsInvalidTotNumGas() {
        ThreadCommunicator.run(2, c -> {
            assertThrows(IllegalArgumentException.class, () -> new DomainDecomposition(c, params, 8, -1, null));
            assertThrows(IllegalArgumentException.class, () -> new DomainDecomposition(c, params, 8, 9, null));
            // MaxPartSph = (int) (1.5 * (3 / 2)) = 1, maxloadsph = 0: 2 * 0 < 3 (C: findSplit fails)
            IllegalArgumentException e = assertThrows(IllegalArgumentException.class,
                    () -> new DomainDecomposition(c, params, 8, 3, null));
            assertTrue(e.getMessage().contains("MaxPartSph"), e.getMessage());
        });
    }

    /**
     * lcdm_gas at np = 2 and 4: the gas exchange moves gas between ranks. On every rank gas is exactly
     * {@code [0, N_gas)}, its SphP data travelled with it, every particle is on the owner of its leaf, and
     * listNumGas/listNumPart are the post-exchange counts.
     */
    @Test
    void decomposesGasAcrossRanks() throws Exception {
        Parameters gp = ParameterFile.parse(TestResources.path("params/lcdm_gas.param"))
                .withOverride(Param.InitCondFile, TestResources.path("ics/lcdm_gas_littleendian.dat").toString())
                .withOverride(Param.OutputListFilename,
                        TestResources.path("params/outputs_lcdm_gas.txt").toString());
        LoadedIcs g = IcLoader.load(gp);
        long tot = g.totNumPart();
        long totGas = g.totNumGas();
        double factor = gp.getDouble(Param.PartAllocFactor);
        for (int np : new int[] {2, 4}) {
            List<RankState> st = ThreadCommunicator.map(np, c -> {
                Particles p = TestDistributions.subsetWithGas(g.particles(), TestDistributions.cStyle(g, c.rank(), np),
                        Particles.maxPart(factor, tot, np), Particles.maxPart(factor, totGas, np));
                for (int i = 0; i < p.gasCount(); i++) {
                    p.entropy()[i] = 1000.0 + p.id()[i]; // tags the SphP data of every gas particle
                }
                DomainDecomposition d = new DomainDecomposition(c, gp, tot, totGas, null);
                d.decompose(p);
                int[] gas = new int[np];
                c.allgather(new int[] {p.gasCount()}, 1, gas);
                int[] all = new int[np];
                c.allgather(new int[] {p.count()}, 1, all);
                assertArrayEquals(gas, d.listNumGas(), "listNumGas is not the post-exchange count");
                assertArrayEquals(all, d.listNumPart(), "listNumPart is not the post-exchange count");
                long[] keys = d.keys();
                for (int i = 0; i < p.count(); i++) {
                    boolean isGas = i < p.gasCount();
                    assertEquals(isGas, p.type()[i] == 0, "rank " + c.rank() + " type of particle " + i);
                    if (isGas) {
                        assertEquals(1000.0 + p.id()[i], p.entropy()[i], "SphP did not move with P at " + i);
                    }
                    assertEquals(d.extent().keyOf(p.pos(), i), keys[i], "key not aligned at " + i);
                    assertEquals(c.rank(), d.split().leafTask()[d.topTree().leafOf(keys[i])],
                            "particle " + i + " not on its owner");
                }
                return new RankState(d, p);
            });
            assertTrue(st.get(0).d.exchanged().length > 0, "np=" + np + ": some particles must move");
            long gasSum = 0;
            int[] got = new int[0];
            for (RankState r : st) {
                gasSum += r.p.gasCount();
                assertTrue(r.p.gasCount() > 0, "np=" + np + ": every rank should own some gas");
                int[] ids = r.ids();
                int off = got.length;
                got = Arrays.copyOf(got, off + ids.length);
                System.arraycopy(ids, 0, got, off, ids.length);
            }
            assertEquals(totGas, gasSum);
            int[] want = Arrays.copyOf(g.particles().id(), g.particles().count());
            Arrays.sort(want);
            Arrays.sort(got);
            assertArrayEquals(want, got, "np=" + np + ": particles lost or duplicated");
        }
    }

    @Test
    void rejectsCountsThatDoNotAddUpToTotal() {
        ThreadCommunicator.run(2, c -> {
            DomainDecomposition d = new DomainDecomposition(c, params, 10);
            Particles p = Particles.allocate(Particles.maxPart(1.5, 10, 2), 0);
            p.setCounts(c.rank() == 0 ? 3 : 4, 0);
            assertThrows(IllegalArgumentException.class, () -> d.decompose(p));
        });
    }

    @Test
    void rejectsStoreSmallerThanMaxPart() {
        ThreadCommunicator.run(2, c -> {
            DomainDecomposition d = new DomainDecomposition(c, params, 10);
            // rank 1's store is too small for MaxPart = 7; both ranks must throw
            Particles p = Particles.allocate(c.rank() == 1 ? 6 : 7, 0);
            p.setCounts(5, 0);
            assertThrows(IllegalArgumentException.class, () -> d.decompose(p));
        });
    }

    @Test
    void rejectsMoreParticlesThanMaxPart() {
        ThreadCommunicator.run(2, c -> {
            DomainDecomposition d = new DomainDecomposition(c, params, 10);
            assertEquals(7, d.maxPart());
            // rank 0's store is large enough for 8, but MaxPart is 7; both ranks must throw
            Particles p = Particles.allocate(14, 0);
            p.setCounts(c.rank() == 0 ? 8 : 2, 0);
            assertThrows(IllegalArgumentException.class, () -> d.decompose(p));
        });
    }

    @Test
    void chargesDomainAndPeanoTimers() {
        long tot = totalGalaxy();
        List<CpuTimers> timers = ThreadCommunicator.map(2, (Communicator c) -> {
            CpuTimers t = new CpuTimers();
            Particles p = TestDistributions.subset(ics.particles(), TestDistributions.cStyle(ics, c.rank(), 2),
                    Particles.maxPart(1.5, tot, 2));
            new DomainDecomposition(c, params, tot, t).decompose(p);
            return t;
        });
        for (CpuTimers t : timers) {
            assertTrue(t.get(CpuTimers.Category.DOMAIN) > 0);
            assertTrue(t.get(CpuTimers.Category.PEANO) > 0);
        }
    }

    /** The saved decomposition comes back field by field; what belongs to the decomposition itself does not. */
    @Test
    void stateRoundTrip() throws Exception {
        for (RankState r : galaxy(3)) {
            ByteArrayOutputStream bytes = new ByteArrayOutputStream();
            r.d.writeState(new DataOutputStream(bytes));
            DataInputStream in = new DataInputStream(new ByteArrayInputStream(bytes.toByteArray()));
            DomainDecomposition.State state = DomainDecomposition.readState(in, 3);
            assertEquals(0, in.available());
            DomainDecomposition d = new DomainDecomposition(new SerialCommunicator(), params, totalGalaxy());
            assertThrows(IllegalStateException.class, d::extent);
            d.restore(state);

            DomainExtent e = r.d.extent();
            assertEquals(e.len(), d.extent().len());
            assertEquals(e.fac(), d.extent().fac());
            assertArrayEquals(e.center(), d.extent().center());
            assertArrayEquals(e.corner(), d.extent().corner());
            TopTree t = r.d.topTree();
            TopTree u = d.topTree();
            assertEquals(t.numNodes(), u.numNodes());
            assertEquals(t.numLeaves(), u.numLeaves());
            for (int no = 0; no < t.numNodes(); no++) {
                assertEquals(t.daughter(no), u.daughter(no));
                assertEquals(t.leaf(no), u.leaf(no));
                assertEquals(t.startKey(no), u.startKey(no));
                assertEquals(t.size(no), u.size(no));
                assertEquals(t.count(no), u.count(no));
            }
            assertArrayEquals(r.d.split().leafTask(), d.split().leafTask());
            assertArrayEquals(r.d.split().startList(), d.split().startList());
            assertArrayEquals(r.d.split().endList(), d.split().endList());
            assertThrows(IllegalStateException.class, d::stats);
            assertThrows(IllegalStateException.class, d::statsMessage);
            assertThrows(IllegalStateException.class, d::keys);
            assertThrows(IllegalStateException.class, d::listNumPart);

            assertThrows(IOException.class, () -> DomainDecomposition.readState(
                    new DataInputStream(new ByteArrayInputStream(bytes.toByteArray())), 2));
        }
    }
}
