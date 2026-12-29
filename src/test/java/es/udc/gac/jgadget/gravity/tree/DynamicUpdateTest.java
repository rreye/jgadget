// SPDX-License-Identifier: GPL-3.0-or-later
// Derived from Gadget-2 (forcetree.c: force_update_len, force_update_node_len_local, force_update_node_len_toptree; predict.c: move_particles; timestep.c), (c) 2005 Volker Springel.
package es.udc.gac.jgadget.gravity.tree;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

import es.udc.gac.jgadget.TestResources;
import es.udc.gac.jgadget.comm.ThreadCommunicator;
import es.udc.gac.jgadget.config.Param;
import es.udc.gac.jgadget.config.ParameterFile;
import es.udc.gac.jgadget.config.Parameters;
import es.udc.gac.jgadget.gravity.DistributedGravity;
import es.udc.gac.jgadget.gravity.Softening;
import es.udc.gac.jgadget.io.IcLoader;
import es.udc.gac.jgadget.io.LoadedIcs;
import es.udc.gac.jgadget.particles.Particles;
import java.time.Duration;
import java.util.Arrays;
import java.util.HashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Random;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Test;

/**
 * Steps without tree rebuild on thread ranks: node drift, node kick, {@code force_update_len} with
 * the lengths of remote top leaves, and the forces of the dynamically updated tree.
 */
class DynamicUpdateTest {

    private static final int SMALL = 6000;
    private static final int BUFFER_MB = 25;
    private static final Duration TIMEOUT = Duration.ofSeconds(60);
    /**
     * Drift time per step (about 2e-3 kpc per step): small enough that few particles change the
     * cell they would be built into, large enough that some nodes, remote leaves included, grow.
     */
    private static final double DT = 1e-5;
    private static final int STEPS = 2;
    /** Rms of the per-ID velocity kick (km/s). */
    private static final double KICK = 20.0;

    private static Parameters params;
    private static Softening softening;
    private static LoadedIcs ics;
    private static int[] small;

    @BeforeAll
    static void load() throws Exception {
        params = ParameterFile.parse(TestResources.path("params/galaxy.param"))
                .withOverride(Param.InitCondFile, TestResources.path("ics/galaxy_littleendian.dat").toString());
        softening = Softening.create(params);
        ics = IcLoader.load(params);
        small = DecomposedSet.firstIds(ics.particles(), SMALL);
    }

    private static double totalMass(int[] idx) {
        double m = 0;
        for (int g : idx) {
            m += ics.particles().mass()[g];
        }
        return m;
    }

    /** The kick of particle {@code id} in step {@code step}: the same on every np. */
    private static double[] kickOf(int id, int step) {
        Random r = new Random(1000003L * id + step);
        return new double[] {KICK * r.nextGaussian(), KICK * r.nextGaussian(), KICK * r.nextGaussian()};
    }

    // ------------------------------------------------------------------ dynamic sequence

    /**
     * Per-ID forces after the dynamic steps, the final positions, whether a remote leaf grew, and
     * (np=1 only, else empty) the forces of the tree rebuilt at the final positions.
     */
    private record Dyn(Map<Integer, double[]> acc, Map<Integer, double[]> pos, boolean remoteLeafGrew,
            Map<Integer, double[]> rebuiltAcc) {}

    /**
     * Builds the tree on {@code np} ranks and runs {@link #STEPS} steps without rebuild: kick
     * ({@code vel += dv}, {@link Octree#kickNodes}), drift ({@code pos += vel * DT},
     * {@link Octree#driftNodes}), {@link TreeSync#updateLengths}, {@link TreeSync#updatePseudoParticles},
     * then the Barnes-Hut forces with {@link DistributedGravity#compute}. On one rank the tree is
     * then rebuilt from the final positions below the same top level (same root cube, so only the
     * dynamic update differs) and the forces are computed again.
     */
    private static Dyn dynamic(int np) {
        List<Dyn> outs = ThreadCommunicator.map(np, c -> {
            DecomposedSet s = DecomposedSet.build(c, params, softening, ics.particles(), small);
            Particles p = s.p();
            Octree t = s.tree();
            TreeSync sync = new TreeSync(c, t, s.top(), softening);
            TreeWalk walk = new TreeWalk(t, p, softening, params, 1.0, false);
            DistributedGravity g = new DistributedGravity(c, t, s.top(), walk, p, BUFFER_MB);
            int n = p.count();
            double[] len0 = Arrays.copyOf(t.len(), t.numNodes());
            for (int step = 0; step < STEPS; step++) {
                for (int i = 0; i < n; i++) {
                    double[] dv = kickOf(p.id()[i], step);
                    for (int k = 0; k < 3; k++) {
                        p.vel()[3 * i + k] += dv[k];
                    }
                    t.kickNodes(i, dv[0], dv[1], dv[2]);
                }
                for (int i = 0; i < 3 * n; i++) {
                    p.pos()[i] += p.vel()[i] * DT;
                }
                t.driftNodes(DT);
                sync.updateLengths();
                sync.updatePseudoParticles();
            }
            boolean grew = false;
            for (int leaf = 0; leaf < t.numTopLeaves(); leaf++) {
                int k = t.domainNodeIndex()[leaf] - t.firstNode();
                if (!s.top().isLocal(leaf) && t.len()[k] > len0[k]) {
                    grew = true;
                }
            }
            for (int i = 0; i < n; i++) {
                p.tiEndStep()[i] = 0;
            }
            g.compute(0, true);
            Map<Integer, double[]> acc = forces(p);
            Map<Integer, double[]> pos = new HashMap<>();
            for (int i = 0; i < n; i++) {
                pos.put(p.id()[i], Arrays.copyOfRange(p.pos(), 3 * i, 3 * i + 3));
            }
            Map<Integer, double[]> rebuiltAcc = new HashMap<>();
            if (np == 1) {
                double half = 0.5 * s.top().rootLen();
                for (int i = 0; i < n; i++) {
                    for (int k = 0; k < 3; k++) {
                        assertTrue(Math.abs(p.pos()[3 * i + k] - s.top().rootCenter()[k]) < half,
                                "particle " + i + " left the root cube");
                    }
                }
                t.rebuild(p, n, s.top());
                sync.updatePseudoParticles();
                g.compute(0, true);
                rebuiltAcc = forces(p);
            }
            return new Dyn(acc, pos, grew, rebuiltAcc);
        });
        Map<Integer, double[]> acc = new HashMap<>();
        Map<Integer, double[]> pos = new HashMap<>();
        boolean grew = false;
        for (Dyn o : outs) {
            acc.putAll(o.acc);
            pos.putAll(o.pos);
            grew |= o.remoteLeafGrew;
        }
        return new Dyn(acc, pos, grew, outs.get(0).rebuiltAcc);
    }

    private static Map<Integer, double[]> forces(Particles p) {
        Map<Integer, double[]> acc = new HashMap<>();
        for (int i = 0; i < p.count(); i++) {
            acc.put(p.id()[i], Arrays.copyOfRange(p.gravAccel(), 3 * i, 3 * i + 3));
        }
        return acc;
    }

    /** Sorted per-ID relative errors {@code |a - a1| / |a1|} over the IDs of {@code expected}. */
    private static double[] relErrors(Map<Integer, double[]> expected, Map<Integer, double[]> actual) {
        assertEquals(expected.keySet(), actual.keySet());
        double[] out = new double[expected.size()];
        int n = 0;
        for (Map.Entry<Integer, double[]> e : expected.entrySet()) {
            double[] a1 = e.getValue();
            double[] a = actual.get(e.getKey());
            double dx = a[0] - a1[0];
            double dy = a[1] - a1[1];
            double dz = a[2] - a1[2];
            out[n++] = Math.sqrt(dx * dx + dy * dy + dz * dz)
                    / Math.sqrt(a1[0] * a1[0] + a1[1] * a1[1] + a1[2] * a1[2]);
        }
        Arrays.sort(out);
        return out;
    }

    /**
     * Checks the dynamic forces against those of the rebuilt tree. The node moments of both trees
     * agree to round-off (the drifted and kicked {@code s}, {@code vs} are the rebuilt sums), so most
     * particles get the same force to round-off: the median error is at round-off level. The rest
     * differs because the enlarged nodes and the particles that would be built into another cell
     * change some opening decisions: the 99th percentile and the rms stay below 1e-3 (a few
     * isolated particles reach a few 1e-3, the size of the Barnes-Hut error itself).
     */
    private static void assertCloseToRebuilt(double[] e, String what) {
        double rms = 0;
        for (double x : e) {
            rms += x * x;
        }
        rms = Math.sqrt(rms / e.length);
        double median = e[e.length / 2];
        double p99 = e[(int) (0.99 * e.length)];
        double max = e[e.length - 1];
        System.out.printf(Locale.ROOT, "%s vs rebuilt: median %.3e, p99 %.3e, rms %.3e, max %.3e%n", what, median,
                p99, rms, max);
        assertTrue(median < 1e-12, what + " median " + median);
        assertTrue(p99 < 1e-3, what + " p99 " + p99);
        assertTrue(rms < 1e-3, what + " rms " + rms);
        assertTrue(max < 1e-2, what + " max " + max);
        assertTrue(max > 1e-6, what + ": the dynamic tree must open differently somewhere, max " + max);
    }

    @Test
    void dynamicStepMatchesRebuildWithinTolerance() {
        Dyn one = dynamic(1);
        assertCloseToRebuilt(relErrors(one.rebuiltAcc, one.acc), "np=1");
        for (int np : new int[] {2, 3}) {
            Dyn d = dynamic(np);
            assertTrue(d.remoteLeafGrew, "np=" + np + ": some remote leaf must be enlarged");
            for (Map.Entry<Integer, double[]> e : one.pos.entrySet()) {
                double[] x = d.pos.get(e.getKey());
                for (int k = 0; k < 3; k++) {
                    assertEquals(e.getValue()[k], x[k], 0.0, "np=" + np + " id " + e.getKey() + " position");
                }
            }
            double[] eOne = relErrors(one.acc, d.acc);
            System.out.printf(Locale.ROOT, "np=%d dynamic vs np=1 dynamic: max rel error %.3e%n", np,
                    eOne[eOne.length - 1]);
            assertTrue(eOne[eOne.length - 1] < 1e-12, "np=" + np + " vs np=1 dynamic: " + eOne[eOne.length - 1]);
            assertCloseToRebuilt(relErrors(one.rebuiltAcc, d.acc), "np=" + np);
        }
    }

    // ------------------------------------------------------------------ lengths

    /** Node lengths, centers and fathers of one rank before and after the update. */
    private record Lens(TopLevel top, Octree t, double[] before, double[] after, boolean grew) {}

    /**
     * Drifts the particles on {@code np} ranks with random velocities large enough to leave their
     * nodes, then {@link Octree#driftNodes} and {@link TreeSync#updateLengths}.
     */
    private static List<Lens> driftAndUpdate(int np, double dt) {
        return ThreadCommunicator.map(np, c -> {
            DecomposedSet s = DecomposedSet.build(c, params, softening, ics.particles(), small);
            Particles p = s.p();
            Octree t = s.tree();
            double[] before = Arrays.copyOf(t.len(), t.numNodes());
            for (int i = 0; i < p.count(); i++) {
                double[] v = kickOf(p.id()[i], 7);
                for (int k = 0; k < 3; k++) {
                    p.pos()[3 * i + k] += (p.vel()[3 * i + k] + 10 * v[k]) * dt;
                }
            }
            t.driftNodes(dt);
            new TreeSync(c, t, s.top(), softening).updateLengths();
            double[] after = Arrays.copyOf(t.len(), t.numNodes());
            boolean grew = false;
            for (int k = 0; k < after.length; k++) {
                grew |= after[k] > before[k];
            }
            // Containment of the particles in their parent nodes.
            int base = t.firstNode();
            for (int i = 0; i < p.count(); i++) {
                int k = t.particleFather()[i] - base;
                double[] cen = {t.cx()[k], t.cy()[k], t.cz()[k]};
                for (int q = 0; q < 3; q++) {
                    double d = Math.abs(p.pos()[3 * i + q] - cen[q]);
                    assertTrue(d + d <= after[k], "rank " + c.rank() + " particle " + i + " outside its node");
                }
            }
            return new Lens(s.top(), t, before, after, grew);
        });
    }

    @Test
    void lengthsOnlyGrow() {
        for (int np : new int[] {1, 2, 3}) {
            List<Lens> ranks = driftAndUpdate(np, 1e-3);
            for (int r = 0; r < np; r++) {
                Lens l = ranks.get(r);
                Octree t = l.t;
                int base = t.firstNode();
                assertTrue(l.grew, "np=" + np + " rank " + r + ": some node must grow");
                for (int k = 0; k < l.after.length; k++) {
                    String what = "np=" + np + " rank " + r + " node " + k;
                    assertTrue(l.after[k] >= l.before[k], what + " shrank");
                    int f = t.father()[k];
                    if (f >= 0) {
                        // Each node lies in its father to the 0.999999 slack of C (x offset only).
                        int pk = f - base;
                        double d = Math.abs(t.cx()[pk] - t.cx()[k]);
                        assertTrue(0.999999 * (d + d + l.after[k]) <= l.after[pk], what + " outside its father");
                    }
                }
            }
        }
    }

    @Test
    void remoteLeafLengthsPropagate() {
        for (int np : new int[] {2, 3}) {
            int[] movedLeaf = new int[1];
            List<Lens> ranks = ThreadCommunicator.map(np, c -> {
                DecomposedSet s = DecomposedSet.build(c, params, softening, ics.particles(), small);
                Particles p = s.p();
                Octree t = s.tree();
                TopLevel top = s.top();
                int base = t.firstNode();
                double[] before = Arrays.copyOf(t.len(), t.numNodes());
                if (c.rank() == 0) {
                    // Push one particle of a local leaf (not the root) just outside that leaf.
                    int i = 0;
                    int leaf = top.leafOf(p.pos(), i);
                    int k = t.domainNodeIndex()[leaf] - base;
                    assertTrue(t.father()[k] >= 0, "the leaf must not be the root");
                    p.pos()[3 * i] = t.cx()[k] + 0.75 * t.len()[k];
                    movedLeaf[0] = leaf;
                }
                new TreeSync(c, t, top, softening).updateLengths();
                return new Lens(top, t, before, Arrays.copyOf(t.len(), t.numNodes()), false);
            });
            int leaf = movedLeaf[0];
            Lens owner = ranks.get(0);
            int ko = owner.t.domainNodeIndex()[leaf] - owner.t.firstNode();
            assertTrue(owner.after[ko] >= 1.5 * (1 - 1e-5) * owner.before[ko],
                    "np=" + np + ": the owner's leaf must grow");
            for (int r = 0; r < np; r++) {
                Lens l = ranks.get(r);
                Octree t = l.t;
                int base = t.firstNode();
                for (int lf = 0; lf < t.numTopLeaves(); lf++) {
                    int k = t.domainNodeIndex()[lf] - base;
                    Lens o = ranks.get(t.topLevel().task(lf));
                    int kk = o.t.domainNodeIndex()[lf] - o.t.firstNode();
                    assertEquals(o.after[kk], l.after[k], 0.0, "np=" + np + " rank " + r + " leaf " + lf);
                }
                // The ancestors of the enlarged leaf contain it on every rank.
                int k = t.domainNodeIndex()[leaf] - base;
                assertEquals(owner.after[ko], l.after[k], 0.0);
                for (int f = t.father()[k]; f >= 0; f = t.father()[k]) {
                    int pk = f - base;
                    double d = Math.abs(t.cx()[pk] - t.cx()[k]);
                    assertTrue(0.999999 * (d + d + l.after[k]) <= l.after[pk],
                            "np=" + np + " rank " + r + " ancestor " + f);
                    k = pk;
                }
            }
        }
    }

    // ------------------------------------------------------------------ kick

    /**
     * The node kick rounds as C does ({@code Extnodes[no].vs[j] += dv[j] * P[i].Mass / Nodes[no].u.d.mass},
     * timestep.c:336, i.e. {@code (dv * m) / M}), not as {@code dv * (m / M)}: the two differ in the last
     * bit for a sizeable fraction of kicks, and that bit reaches the node centers of mass and, through
     * them, the forces. Compared with tolerance 0 against the sequential expression, over every particle.
     */
    @Test
    void kickRoundsLikeC() {
        ThreadCommunicator.run(1, TIMEOUT, c -> {
            DecomposedSet s = DecomposedSet.build(c, params, softening, ics.particles(), small);
            Octree t = s.tree();
            Particles p = s.p();
            int base = t.firstNode();
            int n = t.numNodes();
            double[] vx = Arrays.copyOf(t.vx(), n);
            double[] vy = Arrays.copyOf(t.vy(), n);
            double[] vz = Arrays.copyOf(t.vz(), n);
            int nChanged = 0;
            for (int i = 0; i < p.count(); i++) {
                double[] dv = kickOf(p.id()[i], 7);
                double m = p.mass()[i];
                for (int no = t.particleFather()[i]; no >= 0; no = t.father()[no - base]) {
                    int k = no - base;
                    vx[k] += dv[0] * m / t.mass()[k];
                    vy[k] += dv[1] * m / t.mass()[k];
                    vz[k] += dv[2] * m / t.mass()[k];
                }
                t.kickNodes(i, dv[0], dv[1], dv[2]);
            }
            for (int k = 0; k < n; k++) {
                assertEquals(vx[k], t.vx()[k], 0.0, "node " + k + " vx");
                assertEquals(vy[k], t.vy()[k], 0.0, "node " + k + " vy");
                assertEquals(vz[k], t.vz()[k], 0.0, "node " + k + " vz");
                nChanged += vx[k] != 0 ? 1 : 0;
            }
            assertTrue(nChanged > 0, "the kicks must reach the nodes");
        });
    }

    @Test
    void kickReachesRoot() {
        final int np = 2;
        final double total = totalMass(small);
        final double[] dv = {3.0, -5.0, 7.0};
        ThreadCommunicator.run(np, TIMEOUT, c -> {
            DecomposedSet s = DecomposedSet.build(c, params, softening, ics.particles(), small);
            Octree t = s.tree();
            Particles p = s.p();
            int base = t.firstNode();
            int n = t.numNodes();
            assertEquals(total, t.mass()[0], 1e-12 * total, "rank " + c.rank() + " root mass");
            double[] vx = Arrays.copyOf(t.vx(), n);
            double[] vy = Arrays.copyOf(t.vy(), n);
            double[] vz = Arrays.copyOf(t.vz(), n);
            int i = p.count() / 2;
            if (c.rank() == 1) {
                t.kickNodes(i, dv[0], dv[1], dv[2]);
            }
            boolean[] onChain = new boolean[n];
            int topNodes = 0;
            if (c.rank() == 1) {
                for (int no = t.particleFather()[i]; no >= 0; no = t.father()[no - base]) {
                    onChain[no - base] = true;
                    topNodes += Octree.isTopNode(t.bitflags()[no - base]) ? 1 : 0;
                }
                assertTrue(topNodes >= 2, "the chain must cross a top leaf and the root: " + topNodes);
            }
            double m = p.mass()[i];
            for (int k = 0; k < n; k++) {
                String what = "rank " + c.rank() + " node " + k;
                double f = onChain[k] ? m / t.mass()[k] : 0.0;
                assertEquals(vx[k] + dv[0] * f, t.vx()[k], 1e-12 * (Math.abs(vx[k]) + 1), what + " vx");
                assertEquals(vy[k] + dv[1] * f, t.vy()[k], 1e-12 * (Math.abs(vy[k]) + 1), what + " vy");
                assertEquals(vz[k] + dv[2] * f, t.vz()[k], 1e-12 * (Math.abs(vz[k]) + 1), what + " vz");
            }
            if (c.rank() == 1) {
                // The root holds the mass of both ranks: dv m / M_total.
                assertEquals(vx[0] + dv[0] * m / total, t.vx()[0], 1e-12 * (Math.abs(vx[0]) + 1), "root vx");
                assertTrue(t.vz()[0] != vz[0], "the root must be kicked");
            }
        });
    }
}
