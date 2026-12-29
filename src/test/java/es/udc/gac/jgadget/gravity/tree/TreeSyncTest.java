// SPDX-License-Identifier: GPL-3.0-or-later
// Derived from Gadget-2 (forcetree.c: force_treeupdate_pseudos), (c) 2005 Volker Springel.
package es.udc.gac.jgadget.gravity.tree;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import es.udc.gac.jgadget.TestResources;
import es.udc.gac.jgadget.comm.Communicator;
import es.udc.gac.jgadget.comm.RankLocalException;
import es.udc.gac.jgadget.comm.SerialCommunicator;
import es.udc.gac.jgadget.comm.ThreadCommunicator;
import es.udc.gac.jgadget.config.Param;
import es.udc.gac.jgadget.config.ParameterFile;
import es.udc.gac.jgadget.config.Parameters;
import es.udc.gac.jgadget.domain.DomainDecomposition;
import es.udc.gac.jgadget.domain.LoadBalance;
import es.udc.gac.jgadget.domain.TestDistributions;
import es.udc.gac.jgadget.gravity.Softening;
import es.udc.gac.jgadget.io.IcLoader;
import es.udc.gac.jgadget.io.LoadedIcs;
import es.udc.gac.jgadget.particles.Particles;
import java.lang.reflect.InvocationTargetException;
import java.lang.reflect.Proxy;
import java.time.Duration;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Random;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Test;

class TreeSyncTest {

    private static final double ALLOC_FACTOR = 1.5;
    /** Deadlock timeout: an asymmetric exchange schedule fails in seconds, not after a minute. */
    private static final Duration TIMEOUT = Duration.ofSeconds(10);
    private static final int[] NPS = {1, 2, 3, 5, 8};
    /** {@code TAG_DMOM} of Gadget-2's tags.h. */
    private static final int TAG_DMOM = 15;

    private static Parameters params;
    /**
     * Galaxy softenings plus a gas softening (type 0) larger than any other, so that a moment with
     * soft type 0 must win the merge. Galaxy has no gas, so the decomposition and build do not change.
     */
    private static Softening softening;
    private static LoadedIcs ics;
    private static final Map<Integer, List<Snap>> SYNCED = new HashMap<>();

    /** Copy of the node data of one tree. */
    private record Nodes(double[] mass, double[] sx, double[] sy, double[] sz, double[] vx, double[] vy,
            double[] vz, int[] bitflags) {
        static Nodes of(Octree t) {
            int n = t.numNodes();
            return new Nodes(Arrays.copyOf(t.mass(), n), Arrays.copyOf(t.sx(), n), Arrays.copyOf(t.sy(), n),
                    Arrays.copyOf(t.sz(), n), Arrays.copyOf(t.vx(), n), Arrays.copyOf(t.vy(), n),
                    Arrays.copyOf(t.vz(), n), Arrays.copyOf(t.bitflags(), n));
        }
    }

    /** A rank's top level and tree. */
    private record Built(TopLevel top, Octree t) {}

    /** One rank: its top level, tree, and the node data before and after the update. */
    private record Snap(TopLevel top, Octree t, Nodes before, Nodes after) {}

    @BeforeAll
    static void load() throws Exception {
        params = ParameterFile.parse(TestResources.path("params/galaxy.param"))
                .withOverride(Param.InitCondFile, TestResources.path("ics/galaxy_littleendian.dat").toString())
                .withOverride(Param.SofteningGas, "5.0")
                .withOverride(Param.SofteningGasMaxPhys, "5.0");
        softening = Softening.create(params);
        ics = IcLoader.load(params);
    }

    /** Decomposes galaxy on the ranks of {@code c} and builds this rank's tree. */
    private static Built galaxyTree(Communicator c) {
        long tot = ics.particles().count();
        int np = c.size();
        Particles p = TestDistributions.subset(ics.particles(), TestDistributions.cStyle(ics, c.rank(), np),
                Particles.maxPart(1.5, tot, np));
        DomainDecomposition d = new DomainDecomposition(c, params, tot);
        d.decompose(p);
        TopLevel top = TopLevel.of(d.extent(), d.topTree(), d.split(), c.rank());
        return new Built(top, Octree.build(p, softening, p.count(), ALLOC_FACTOR, top));
    }

    /** Galaxy on {@code np} ranks, one update per rank (cached). */
    private static List<Snap> galaxySynced(int np) {
        return SYNCED.computeIfAbsent(np, TreeSyncTest::runGalaxySync);
    }

    private static List<Snap> runGalaxySync(int np) {
        Snap[] out = new Snap[np];
        ThreadCommunicator.run(np, TIMEOUT, c -> {
            Built b = galaxyTree(c);
            Nodes before = Nodes.of(b.t);
            new TreeSync(c, b.t, b.top, softening).updatePseudoParticles();
            out[c.rank()] = new Snap(b.top, b.t, before, Nodes.of(b.t));
        });
        return List.of(out);
    }

    private static double totalMass() {
        double m = 0;
        for (int i = 0; i < ics.particles().count(); i++) {
            m += ics.particles().mass()[i];
        }
        return m;
    }

    /** Rank owning top leaf {@code leaf}. */
    private static int owner(List<Snap> ranks, int leaf) {
        for (int r = 0; r < ranks.size(); r++) {
            if (ranks.get(r).top.isLocal(leaf)) {
                return r;
            }
        }
        throw new AssertionError("leaf " + leaf + " has no owner");
    }

    /**
     * Checks that every remote leaf of every rank now holds exactly the mass and softening flags
     * of its owner's leaf, and that the top-node bits 0-1 did not change.
     */
    private static void assertLeavesMatchOwners(List<Snap> ranks, String tag) {
        for (int r = 0; r < ranks.size(); r++) {
            Snap s = ranks.get(r);
            Octree t = s.t;
            for (int k = 0; k < t.numNodes(); k++) {
                assertEquals(s.before.bitflags[k] & 3, s.after.bitflags[k] & 3,
                        tag + " rank " + r + " node " + k + ": top-node bits changed");
            }
            for (int leaf = 0; leaf < t.numTopLeaves(); leaf++) {
                int k = t.domainNodeIndex()[leaf] - t.firstNode();
                Snap o = ranks.get(owner(ranks, leaf));
                int ko = o.t.domainNodeIndex()[leaf] - o.t.firstNode();
                String what = tag + " rank " + r + " leaf " + leaf;
                assertEquals(o.before.mass[ko], s.after.mass[k], 0.0, what);
                assertEquals(o.before.bitflags[ko] >> 2, s.after.bitflags[k] >> 2, what);
                if (s.top.isLocal(leaf)) {
                    assertEquals(s.before.sx[k], s.after.sx[k], 0.0, what);
                    assertEquals(s.before.vz[k], s.after.vz[k], 0.0, what);
                }
            }
        }
    }

    @Test
    void topNodeMassEqualsTotalMass() {
        double total = totalMass();
        for (int np : NPS) {
            List<Snap> ranks = galaxySynced(np);
            if (np > 1) {
                assertTrue(ranks.get(0).top.myLast() - ranks.get(0).top.myStart() + 1
                        < ranks.get(0).t.numTopLeaves(), "np=" + np + " must have remote leaves");
            }
            for (int r = 0; r < np; r++) {
                Nodes a = ranks.get(r).after;
                assertEquals(total, a.mass[0], 1e-12 * total, "np=" + np + " rank " + r + " root mass");
                assertEquals(3, a.bitflags[0] & 3);
                assertEquals(1, Octree.maxSoftType(a.bitflags[0]), "np=" + np + " rank " + r);
                assertTrue(Octree.mixedSoftening(a.bitflags[0]), "np=" + np + " rank " + r);
            }
            assertLeavesMatchOwners(ranks, "np=" + np);
        }
    }

    @Test
    void rootMomentsMatchGlobalSums() {
        Particles all = ics.particles();
        double m = 0;
        double[] ms = new double[3];
        double[] mv = new double[3];
        double[] mabsS = new double[3];
        double[] mabsV = new double[3];
        for (int i = 0; i < all.count(); i++) {
            double mi = all.mass()[i];
            m += mi;
            for (int k = 0; k < 3; k++) {
                ms[k] += mi * all.pos()[3 * i + k];
                mv[k] += mi * all.vel()[3 * i + k];
                mabsS[k] += mi * Math.abs(all.pos()[3 * i + k]);
                mabsV[k] += mi * Math.abs(all.vel()[3 * i + k]);
            }
        }
        for (int np : NPS) {
            List<Snap> ranks = galaxySynced(np);
            List<Snap> again = runGalaxySync(np);
            for (int r = 0; r < np; r++) {
                Nodes a = ranks.get(r).after;
                double[] s = {a.sx[0], a.sy[0], a.sz[0]};
                double[] v = {a.vx[0], a.vy[0], a.vz[0]};
                for (int k = 0; k < 3; k++) {
                    String what = "np=" + np + " rank " + r + " k=" + k;
                    assertEquals(ms[k] / m, s[k], 1e-12 * mabsS[k] / m, what + " s");
                    assertEquals(mv[k] / m, v[k], 1e-12 * mabsV[k] / m, what + " vs");
                }
                // Deterministic: the same input gives bitwise the same node data on each rank.
                Nodes b = again.get(r).after;
                String what = "np=" + np + " rank " + r;
                assertTrue(Arrays.equals(a.mass, b.mass), what);
                assertTrue(Arrays.equals(a.sx, b.sx) && Arrays.equals(a.sy, b.sy) && Arrays.equals(a.sz, b.sz),
                        what);
                assertTrue(Arrays.equals(a.vx, b.vx) && Arrays.equals(a.vy, b.vy) && Arrays.equals(a.vz, b.vz),
                        what);
                assertTrue(Arrays.equals(a.bitflags, b.bitflags), what);
            }
        }
    }

    // ------------------------------------------------------------------ empty leaf slices

    /** The five random points of the small-N domain tests. */
    private static double[] fivePoints() {
        Random rnd = new Random(42);
        double[] pos = new double[15];
        for (int i = 0; i < pos.length; i++) {
            pos[i] = rnd.nextDouble();
        }
        return pos;
    }

    private static Particles fiveParticles(int capacity) {
        Particles p = Particles.allocate(capacity, 0);
        p.setCounts(5, 0);
        System.arraycopy(fivePoints(), 0, p.pos(), 0, 15);
        for (int i = 0; i < 5; i++) {
            p.id()[i] = 100 + i;
            p.type()[i] = (byte) (1 + i % 2);
            p.mass()[i] = 0.25 + i;
            p.gravCost()[i] = 1;
        }
        return p;
    }

    /**
     * Five particles on {@code np} ranks where only {@code owners} hold top leaves. The top tree
     * and extent come from a one-rank decomposition (the same on every rank); the leaves are split
     * into contiguous runs over {@code owners} and every other rank gets an empty run
     * ({@code end = start - 1}, as {@code shiftSplit} leaves it). Each rank keeps the particles of
     * its own leaves.
     */
    private static final java.util.concurrent.atomic.AtomicInteger zeroLengthSeen =
            new java.util.concurrent.atomic.AtomicInteger();
    private static final java.util.Queue<String> badZeroOffsets = new java.util.concurrent.ConcurrentLinkedQueue<>();

    private static List<Snap> fiveOnEmptySlices(int np, int[] owners) {
        Parameters prm = params.withOverride(Param.PartAllocFactor, "6");
        Snap[] out = new Snap[np];
        ThreadCommunicator.run(np, TIMEOUT, c -> {
            Particles serial = fiveParticles(Particles.maxPart(6, 5, 1));
            DomainDecomposition d = new DomainDecomposition(new SerialCommunicator(), prm, 5);
            d.decompose(serial);
            int nLeaves = d.topTree().numLeaves();
            assertTrue(nLeaves >= owners.length, "too few leaves: " + nLeaves);
            int[] leafTask = new int[nLeaves];
            int[] start = new int[np];
            int[] end = new int[np];
            int next = 0;
            int o = 0;
            for (int task = 0; task < np; task++) {
                start[task] = next;
                if (o < owners.length && owners[o] == task) {
                    int cnt = (o == owners.length - 1) ? nLeaves - next : nLeaves / owners.length;
                    Arrays.fill(leafTask, next, next + cnt, task);
                    next += cnt;
                    o++;
                }
                end[task] = next - 1;
            }
            LoadBalance.Split split = new LoadBalance.Split(leafTask, start, end, new long[np]);
            TopLevel top = TopLevel.of(d.extent(), d.topTree(), split, c.rank());
            Particles p = Particles.allocate(5, 0);
            int n = 0;
            for (int i = 0; i < serial.count(); i++) {
                if (top.isLocal(d.topTree().leafOf(d.extent().keyOf(serial.pos(), i)))) {
                    System.arraycopy(serial.pos(), 3 * i, p.pos(), 3 * n, 3);
                    System.arraycopy(serial.vel(), 3 * i, p.vel(), 3 * n, 3);
                    p.mass()[n] = serial.mass()[i];
                    p.type()[n] = serial.type()[i];
                    p.id()[n] = serial.id()[i];
                    n++;
                }
            }
            p.setCounts(n, 0);
            Octree t = Octree.build(p, softening, n, 1000.0, top);
            Nodes before = Nodes.of(t);
            Communicator rec = (Communicator) Proxy.newProxyInstance(Communicator.class.getClassLoader(),
                    new Class<?>[] {Communicator.class}, (proxy, method, args) -> {
                        if (method.getName().equals("sendrecv")) {
                            // s, soff, sn, dest, stag, r, roff, rmax, src, rtag
                            if ((int) args[2] == 0) {
                                zeroLengthSeen.incrementAndGet();
                                if ((int) args[1] != 0) {
                                    badZeroOffsets.add("rank " + c.rank() + " send offset " + args[1]);
                                }
                            }
                            if ((int) args[7] == 0) {
                                zeroLengthSeen.incrementAndGet();
                                if ((int) args[6] != 0) {
                                    badZeroOffsets.add("rank " + c.rank() + " receive offset " + args[6]);
                                }
                            }
                        }
                        try {
                            return method.invoke(c, args);
                        } catch (InvocationTargetException e) {
                            throw e.getCause();
                        }
                    });
            new TreeSync(rec, t, top, softening).updatePseudoParticles();
            out[c.rank()] = new Snap(top, t, before, Nodes.of(t));
        });
        return List.of(out);
    }

    @Test
    void emptyLeafSliceDoesNotHang() {
        double total = 0;
        for (int i = 0; i < 5; i++) {
            total += 0.25 + i;
        }
        // np=3: rank 0 empty at the start of the leaf range; np=8: empty ranks before, between and
        // after the owners, including slices that start at numLeaves.
        zeroLengthSeen.set(0);
        badZeroOffsets.clear();
        for (int[] cfg : new int[][] {{3, 1, 2}, {8, 2, 6}}) {
            int np = cfg[0];
            List<Snap> ranks = fiveOnEmptySlices(np, new int[] {cfg[1], cfg[2]});
            int empty = 0;
            for (int r = 0; r < np; r++) {
                Snap s = ranks.get(r);
                if (s.top.myLast() < s.top.myStart()) {
                    empty++;
                }
                assertEquals(total, s.after.mass[0], 1e-14 * total, "np=" + np + " rank " + r);
            }
            assertEquals(np - 2, empty, "np=" + np + " must have ranks without leaves");
            assertLeavesMatchOwners(ranks, "np=" + np);
        }
        assertTrue(zeroLengthSeen.get() > 0, "no zero-length sendrecv was exercised");
        assertTrue(badZeroOffsets.isEmpty(), "zero-length transfers must use offset 0: " + badZeroOffsets);
    }

    // ------------------------------------------------------------------ incremental formula

    /**
     * The update of {@code force_treeupdate_pseudos} (forcetree.c:732-827) for top leaf node
     * {@code k} (array position) with the moments {@code snew}/{@code vsnew}/{@code mnew}/{@code bf},
     * written out on copied arrays: {@code mold}/{@code sold}/{@code vsold} are the leaf's values
     * before the walk and are used unchanged for every ancestor.
     */
    private static void cReference(Nodes n, int[] father, int base, int k, double[] snew, double[] vsnew,
            double mnew, int bf) {
        double[] sold = {n.sx[k], n.sy[k], n.sz[k]};
        double[] vsold = {n.vx[k], n.vy[k], n.vz[k]};
        double mold = n.mass[k];
        int maxsofttype = (bf >> 2) & 7;
        int diffsoftflag = (bf >> 5) & 1;
        int no = k + base;
        do {
            int j = no - base;
            double mm = n.mass[j] + mnew - mold;
            if (mm > 0) {
                n.sx[j] = (n.mass[j] * n.sx[j] + mnew * snew[0] - mold * sold[0]) / mm;
                n.sy[j] = (n.mass[j] * n.sy[j] + mnew * snew[1] - mold * sold[1]) / mm;
                n.sz[j] = (n.mass[j] * n.sz[j] + mnew * snew[2] - mold * sold[2]) / mm;
                n.vx[j] = (n.mass[j] * n.vx[j] + mnew * vsnew[0] - mold * vsold[0]) / mm;
                n.vy[j] = (n.mass[j] * n.vy[j] + mnew * vsnew[1] - mold * vsold[1]) / mm;
                n.vz[j] = (n.mass[j] * n.vz[j] + mnew * vsnew[2] - mold * vsold[2]) / mm;
            }
            n.mass[j] = mm;
            int nodeType = (n.bitflags[j] >> 2) & 7;
            diffsoftflag |= (n.bitflags[j] >> 5) & 1;
            if (maxsofttype == 7) {
                maxsofttype = nodeType;
            } else if (nodeType != 7) {
                if (softening.force(nodeType) > softening.force(maxsofttype)) {
                    maxsofttype = nodeType;
                    diffsoftflag = 1;
                } else if (softening.force(nodeType) < softening.force(maxsofttype)) {
                    diffsoftflag = 1;
                }
            }
            n.bitflags[j] = (n.bitflags[j] & 3) + 4 * maxsofttype + 32 * diffsoftflag;
            no = father[j];
        } while (no >= 0);
    }

    @Test
    void incrementalFormulaMatchesCReference() {
        final int np = 2;
        final double[] ds = {1.0, -2.0, 3.0};
        final double[] dv = {0.5, -0.25, 0.125};
        int[][] moved = new int[np][];
        Snap[] out = new Snap[np];
        ThreadCommunicator.run(np, TIMEOUT, c -> {
            Built b = galaxyTree(c);
            Octree t = b.t;
            TreeSync sync = new TreeSync(c, t, b.top, softening);
            sync.updatePseudoParticles();
            int base = t.firstNode();
            if (c.rank() == 1) {
                // Move the moments of three local leaves of rank 1 (as a drift would): leaves a
                // and b double their mass and shift s and vs; a also gets soft type 0 (gas, the
                // largest softening) without the mixed flag; leaf c loses all its mass.
                int[] abc = new int[3];
                int found = 0;
                for (int leaf = b.top.myStart(); leaf <= b.top.myLast() && found < 3; leaf++) {
                    if (t.mass()[t.domainNodeIndex()[leaf] - base] > 0) {
                        abc[found++] = leaf;
                    }
                }
                assertEquals(3, found);
                for (int i = 0; i < 3; i++) {
                    int k = t.domainNodeIndex()[abc[i]] - base;
                    t.mass()[k] = i < 2 ? 2 * t.mass()[k] : 0.0;
                    t.sx()[k] += ds[0];
                    t.sy()[k] += ds[1];
                    t.sz()[k] += ds[2];
                    t.vx()[k] += dv[0];
                    t.vy()[k] += dv[1];
                    t.vz()[k] += dv[2];
                }
                int ka = t.domainNodeIndex()[abc[0]] - base;
                t.bitflags()[ka] = t.bitflags()[ka] & 3;
                moved[1] = abc;
            }
            Nodes before = Nodes.of(t);
            sync.updatePseudoParticles();
            out[c.rank()] = new Snap(b.top, t, before, Nodes.of(t));
        });
        List<Snap> ranks = List.of(out);

        // Bitwise against the C formula replayed over every remote leaf in ascending order, with
        // the owner's (possibly moved) leaf data as the new moments.
        for (int r = 0; r < np; r++) {
            Snap s = ranks.get(r);
            Octree t = s.t;
            int base = t.firstNode();
            int[] father = Arrays.copyOf(t.father(), t.numNodes());
            Nodes expected = new Nodes(s.before.mass.clone(), s.before.sx.clone(), s.before.sy.clone(),
                    s.before.sz.clone(), s.before.vx.clone(), s.before.vy.clone(), s.before.vz.clone(),
                    s.before.bitflags.clone());
            for (int leaf = 0; leaf < t.numTopLeaves(); leaf++) {
                if (s.top.isLocal(leaf)) {
                    continue;
                }
                Snap o = ranks.get(owner(ranks, leaf));
                int ko = o.t.domainNodeIndex()[leaf] - o.t.firstNode();
                Nodes on = o.before;
                cReference(expected, father, base, t.domainNodeIndex()[leaf] - base,
                        new double[] {on.sx[ko], on.sy[ko], on.sz[ko]},
                        new double[] {on.vx[ko], on.vy[ko], on.vz[ko]}, on.mass[ko], on.bitflags[ko]);
            }
            Nodes a = s.after;
            for (int k = 0; k < t.numNodes(); k++) {
                String what = "rank " + r + " node " + k;
                assertEquals(expected.mass[k], a.mass[k], 0.0, what + " mass");
                assertEquals(expected.sx[k], a.sx[k], 0.0, what + " sx");
                assertEquals(expected.sy[k], a.sy[k], 0.0, what + " sy");
                assertEquals(expected.sz[k], a.sz[k], 0.0, what + " sz");
                assertEquals(expected.vx[k], a.vx[k], 0.0, what + " vx");
                assertEquals(expected.vy[k], a.vy[k], 0.0, what + " vy");
                assertEquals(expected.vz[k], a.vz[k], 0.0, what + " vz");
                assertEquals(expected.bitflags[k], a.bitflags[k], what + " bitflags");
            }
        }

        // Closed form at rank 0 (all three moved leaves are remote there). Before the second call
        // the leaf holds mold = m, sold = s (from the first call); the new moments are
        // mnew = 2m, snew = s + d for a and b, and mnew = 0 for c. So the root gets
        // M' = M + m_a + m_b - m_c and M' s' = M s + sum_{a,b} m (s + 2d) - m_c s_c.
        Snap s0 = ranks.get(0);
        Octree t0 = s0.t;
        int base0 = t0.firstNode();
        int[] abc = moved[1];
        double mRoot = s0.before.mass[0];
        double mNew = mRoot;
        double[] num = {mRoot * s0.before.sx[0], mRoot * s0.before.sy[0], mRoot * s0.before.sz[0]};
        double[] vnum = {mRoot * s0.before.vx[0], mRoot * s0.before.vy[0], mRoot * s0.before.vz[0]};
        for (int i = 0; i < 3; i++) {
            int k = t0.domainNodeIndex()[abc[i]] - base0;
            double mold = s0.before.mass[k];
            assertTrue(mold > 0, "mold must be nonzero for leaf " + abc[i]);
            assertNotEquals(mRoot, mold, "the root must hold other mass than the leaf");
            double[] sold = {s0.before.sx[k], s0.before.sy[k], s0.before.sz[k]};
            double[] vsold = {s0.before.vx[k], s0.before.vy[k], s0.before.vz[k]};
            if (i < 2) {
                mNew += mold;
                for (int q = 0; q < 3; q++) {
                    num[q] += mold * (sold[q] + 2 * ds[q]);
                    vnum[q] += mold * (vsold[q] + 2 * dv[q]);
                }
                assertEquals(2 * mold, s0.after.mass[k], 1e-15 * mold);
                assertEquals(sold[0] + ds[0], s0.after.sx[k], 1e-12 * (Math.abs(sold[0]) + 1));
            } else {
                mNew -= mold;
                for (int q = 0; q < 3; q++) {
                    num[q] -= mold * sold[q];
                    vnum[q] -= mold * vsold[q];
                }
                // mm = 0 at the emptied leaf: mass 0, s and vs kept (no division by zero).
                assertEquals(0.0, s0.after.mass[k], 0.0);
                assertEquals(sold[1], s0.after.sy[k], 0.0);
                assertEquals(vsold[2], s0.after.vz[k], 0.0);
            }
        }
        Nodes a0 = s0.after;
        assertEquals(mNew, a0.mass[0], 1e-14 * mNew, "root mass");
        double[] sRoot = {a0.sx[0], a0.sy[0], a0.sz[0]};
        double[] vRoot = {a0.vx[0], a0.vy[0], a0.vz[0]};
        for (int q = 0; q < 3; q++) {
            assertEquals(num[q] / mNew, sRoot[q], 1e-10, "root s " + q);
            assertEquals(vnum[q] / mNew, vRoot[q], 1e-10, "root vs " + q);
        }
        // Leaf a's soft type 0 has the largest softening: it wins up to the root, mixed.
        int ka = t0.domainNodeIndex()[abc[0]] - base0;
        assertEquals((s0.before.bitflags[ka] & 3) + 32, a0.bitflags[ka], "leaf a bitflags");
        assertEquals(3 + 32, a0.bitflags[0], "root bitflags");
    }

    // ------------------------------------------------------------------ exchange schedule

    @Test
    void np5HasNoMissingPartnerPairs() {
        for (int np : new int[] {5, 3}) {
            @SuppressWarnings("unchecked")
            List<int[]>[] calls = new List[np];
            Snap[] out = new Snap[np];
            ThreadCommunicator.run(np, TIMEOUT, c -> {
                List<int[]> mine = new ArrayList<>();
                calls[c.rank()] = mine;
                Communicator rec = (Communicator) Proxy.newProxyInstance(Communicator.class.getClassLoader(),
                        new Class<?>[] {Communicator.class}, (proxy, method, args) -> {
                            if (method.getName().equals("sendrecv")) {
                                // sn, dest, stag, rmax, src, rtag
                                mine.add(new int[] {(int) args[2], (int) args[3], (int) args[4], (int) args[7],
                                    (int) args[8], (int) args[9]});
                                assertTrue(args[0] != args[5], "send and receive buffers must be distinct arrays");
                            }
                            try {
                                return method.invoke(c, args);
                            } catch (InvocationTargetException e) {
                                throw e.getCause();
                            }
                        });
                Built b = galaxyTree(c);
                Nodes before = Nodes.of(b.t);
                new TreeSync(rec, b.t, b.top, softening).updatePseudoParticles();
                out[c.rank()] = new Snap(b.top, b.t, before, Nodes.of(b.t));
            });
            List<Snap> ranks = List.of(out);
            for (int r = 0; r < np; r++) {
                TopLevel top = ranks.get(r).top;
                int[] seen = new int[np];
                for (int[] call : calls[r]) {
                    int partner = call[1];
                    String what = "np=" + np + " rank " + r + " partner " + partner;
                    assertEquals(partner, call[4], what + ": src != dest");
                    assertEquals(TAG_DMOM, call[2], what);
                    assertEquals(TAG_DMOM, call[5], what);
                    assertEquals((top.myLast() - top.myStart() + 1) * DomainMomentCodec.BYTES, call[0], what);
                    assertEquals((top.lastOf(partner) - top.startOf(partner) + 1) * DomainMomentCodec.BYTES,
                            call[3], what);
                    seen[partner]++;
                }
                for (int q = 0; q < np; q++) {
                    assertEquals(q == r ? 0 : 1, seen[q], "np=" + np + " rank " + r + " exchanges with " + q);
                }
            }
            assertLeavesMatchOwners(ranks, "np=" + np);
        }
    }

    @Test
    void rejectsTreeOfAnotherTopLevel() {
        ThreadCommunicator.run(2, TIMEOUT, c -> {
            Built b = galaxyTree(c);
            Built other = galaxyTree(c);
            TreeSync sync = new TreeSync(c, b.t, other.top, softening);
            assertThrows(RankLocalException.class, sync::updatePseudoParticles);
            assertThrows(RankLocalException.class, sync::updateLengths);
        });
    }

    @Test
    void rejectsTopLevelOfAnotherRankCount() {
        ThreadCommunicator.run(2, TIMEOUT, c -> {
            Built b = galaxyTree(c);
            Particles p = TestDistributions.subset(ics.particles(), new int[] {0, 1, 2}, 10);
            TopLevel single = TopLevel.single(p, 3);
            Octree t = Octree.build(p, softening, 3, ALLOC_FACTOR, single);
            assertEquals(1, single.numTasks());
            assertEquals(2, b.top.numTasks());
            assertThrows(IllegalArgumentException.class, () -> new TreeSync(c, t, single, softening));
        });
    }
}
