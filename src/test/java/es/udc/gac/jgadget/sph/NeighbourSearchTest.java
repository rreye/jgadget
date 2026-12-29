// SPDX-License-Identifier: GPL-3.0-or-later
// Derived from Gadget-2 (ngb.c: ngb_treefind_variable, ngb_treefind_pairs, ngb_clear_buf), (c) 2005 Volker Springel.
package es.udc.gac.jgadget.sph;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

import es.udc.gac.jgadget.TestResources;
import es.udc.gac.jgadget.comm.ThreadCommunicator;
import es.udc.gac.jgadget.config.ParameterFile;
import es.udc.gac.jgadget.config.Parameters;
import es.udc.gac.jgadget.gravity.Softening;
import es.udc.gac.jgadget.gravity.tree.DecomposedSet;
import es.udc.gac.jgadget.gravity.tree.Octree;
import es.udc.gac.jgadget.gravity.tree.TopLevel;
import es.udc.gac.jgadget.particles.Particles;
import java.time.Duration;
import java.util.List;
import java.util.Random;
import java.util.Set;
import java.util.TreeSet;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Test;

class NeighbourSearchTest {

    private static Parameters params;
    private static Softening softening;

    @BeforeAll
    static void load() throws Exception {
        params = ParameterFile.parse(TestResources.path("params/galaxy.param"));
        softening = Softening.create(params);
    }

    /** {@code n} random particles in the unit cube; the first {@code nGas} are gas, the rest type 1. */
    private static Particles random(int n, int nGas, long seed) {
        Particles p = Particles.allocate(n, n);
        p.setCounts(n, nGas);
        Random rnd = new Random(seed);
        for (int i = 0; i < n; i++) {
            for (int k = 0; k < 3; k++) {
                p.pos()[3 * i + k] = rnd.nextDouble();
            }
            p.mass()[i] = 1.0;
            p.id()[i] = i + 1;
            p.type()[i] = (byte) (i < nGas ? 0 : 1);
        }
        return p;
    }

    private static Octree single(Particles p) {
        return Octree.build(p, softening, p.count(), 1.5, TopLevel.single(p, p.count()));
    }

    private static boolean inCube(Particles p, int i, double[] c, double h) {
        for (int k = 0; k < 3; k++) {
            double d = p.pos()[3 * i + k] - c[k];
            if (d < -h || d > h) {
                return false;
            }
        }
        return true;
    }

    private static boolean inSphere(Particles p, int i, double[] c, double h) {
        double r2 = 0;
        for (int k = 0; k < 3; k++) {
            double d = p.pos()[3 * i + k] - c[k];
            r2 += d * d;
        }
        return r2 < h * h;
    }

    @Test
    void matchesBruteForceBoxSelection() {
        Particles p = random(600, 400, 11);
        Octree t = single(p);
        NeighbourSearch ngb = new NeighbourSearch(t, p);
        Random rnd = new Random(5);
        int[] start = new int[1];
        for (int q = 0; q < 50; q++) {
            double[] c = {rnd.nextDouble(), rnd.nextDouble(), rnd.nextDouble()};
            double h = 0.02 + 0.3 * rnd.nextDouble();
            start[0] = t.rootNode();
            int n = ngb.findVariable(c[0], c[1], c[2], h, start, null);
            assertEquals(-1, start[0]);
            Set<Integer> got = new TreeSet<>();
            for (int i = 0; i < n; i++) {
                got.add(ngb.list()[i]);
            }
            assertEquals(n, got.size(), "no duplicates");
            Set<Integer> want = new TreeSet<>();
            for (int i = 0; i < p.count(); i++) {
                if (p.type()[i] == 0 && inCube(p, i, c, h)) {
                    want.add(i);
                }
            }
            assertEquals(want, got, "query " + q);
        }
    }

    @Test
    void pseudoParticlesFlagTheirTasks() {
        int n = 3000;
        Particles all = random(n, n, 77);
        int[] idx = new int[n];
        for (int i = 0; i < n; i++) {
            idx[i] = i;
        }
        final int np = 3;
        List<DecomposedSet> ranks = ThreadCommunicator.map(np,
                c -> DecomposedSet.build(c, params, softening, all, idx));
        for (int r = 0; r < np; r++) {
            DecomposedSet s = ranks.get(r);
            TopLevel top = s.top();
            NeighbourSearch ngb = new NeighbourSearch(s.tree(), s.p());
            boolean[] flags = new boolean[np];
            int[] start = {s.tree().rootNode()};
            ngb.findVariable(0.5, 0.5, 0.5, 10.0, start, flags);
            assertEquals(-1, start[0]);
            for (int q = 0; q < np; q++) {
                boolean owns = top.lastOf(q) >= top.startOf(q);
                assertEquals(q != r && owns, flags[q], "rank " + r + " flag for task " + q);
            }
            assertFalse(flags[r]);
        }
    }

    @Test
    void overflowResumesAndClearsBuffer() {
        Particles p = random(100, 100, 3);
        Octree t = single(p);
        NeighbourSearch ngb = new NeighbourSearch(t, p, 0.0, 8);
        double[] c = {0.5, 0.5, 0.5};
        double h = 0.5;
        int[] start = {t.rootNode()};
        Set<Integer> got = new TreeSet<>();
        int returned = 0;
        int batches = 0;
        do {
            int n = ngb.findVariable(c[0], c[1], c[2], h, start, null);
            assertTrue(n <= 8);
            batches++;
            returned += n;
            for (int i = 0; i < n; i++) {
                int j = ngb.list()[i];
                if (inSphere(p, j, c, h)) {
                    got.add(j);
                }
            }
        } while (start[0] >= 0);
        Set<Integer> want = new TreeSet<>();
        int cube = 0;
        for (int i = 0; i < p.count(); i++) {
            if (inSphere(p, i, c, h)) {
                want.add(i);
            }
            if (inCube(p, i, c, h)) {
                cube++;
            }
        }
        assertTrue(batches > 1, "the search was resumed");
        assertTrue(returned < cube, "clearBuf dropped corner particles: " + returned + " of " + cube);
        assertEquals(want, got);
    }

    /** As {@link #random} with a smoothing length in [0.01, 0.09) for the gas particles. */
    private static Particles randomGas(int n, int nGas, long seed) {
        Particles p = random(n, nGas, seed);
        Random rnd = new Random(seed + 1000);
        for (int i = 0; i < nGas; i++) {
            p.hsml()[i] = 0.01 + 0.08 * rnd.nextDouble();
        }
        return p;
    }

    /** Gas particles whose cube of half side {@code max(Hsml_j, h)} around {@code c} contains them. */
    private static Set<Integer> widenedCube(Particles p, double[] c, double h) {
        Set<Integer> want = new TreeSet<>();
        for (int i = 0; i < p.gasCount(); i++) {
            if (inCube(p, i, c, Math.max(p.hsml()[i], h))) {
                want.add(i);
            }
        }
        return want;
    }

    private static double r2(Particles p, int i, double[] c) {
        double r2 = 0;
        for (int k = 0; k < 3; k++) {
            double d = p.pos()[3 * i + k] - c[k];
            r2 += d * d;
        }
        return r2;
    }

    private static Set<Integer> pairs(NeighbourSearch ngb, Octree t, double[] c, double h) {
        int[] start = {t.rootNode()};
        int n = ngb.findPairs(c[0], c[1], c[2], h, start, null);
        assertEquals(-1, start[0]);
        Set<Integer> got = new TreeSet<>();
        for (int i = 0; i < n; i++) {
            got.add(ngb.list()[i]);
        }
        assertEquals(n, got.size(), "no duplicates");
        return got;
    }

    @Test
    void matchesBruteForceWidenedCube() {
        Particles p = randomGas(600, 400, 21);
        p.hsml()[17] = 0.4; // one wide kernel, found from far away only through hmax
        Octree t = single(p);
        NeighbourSearch ngb = new NeighbourSearch(t, p);
        Random rnd = new Random(8);
        for (int q = 0; q < 50; q++) {
            double[] c = {rnd.nextDouble(), rnd.nextDouble(), rnd.nextDouble()};
            double h = 0.01 + 0.1 * rnd.nextDouble();
            assertEquals(widenedCube(p, c, h), pairs(ngb, t, c, h), "query " + q);
        }
    }

    @Test
    void enlargedHmaxGivesASupersetThatFiltersToTheSameSphere() {
        Particles p = randomGas(600, 400, 31);
        Octree t = single(p);
        NeighbourSearch ngb = new NeighbourSearch(t, p);
        Random rnd = new Random(9);
        double[][] centres = new double[50][3];
        double[] radii = new double[50];
        List<Set<Integer>> exact = new java.util.ArrayList<>();
        for (int q = 0; q < 50; q++) {
            for (int k = 0; k < 3; k++) {
                centres[q][k] = rnd.nextDouble();
            }
            radii[q] = 0.01 + 0.1 * rnd.nextDouble();
            exact.add(pairs(ngb, t, centres[q], radii[q]));
        }
        for (int k = 0; k < t.hmax().length; k++) {
            t.hmax()[k] *= 3;
        }
        for (int q = 0; q < 50; q++) {
            Set<Integer> wide = pairs(ngb, t, centres[q], radii[q]);
            assertTrue(wide.containsAll(exact.get(q)), "query " + q);
            // the particle test uses the particle's own Hsml, so only the tree walk sees the larger hmax
            assertEquals(exact.get(q), wide, "query " + q);
            Set<Integer> filtered = new TreeSet<>();
            Set<Integer> sphere = new TreeSet<>();
            for (int j = 0; j < p.gasCount(); j++) {
                double r2 = r2(p, j, centres[q]);
                if (r2 < radii[q] * radii[q] || r2 < p.hsml()[j] * p.hsml()[j]) {
                    sphere.add(j);
                }
                if (wide.contains(j) && (r2 < radii[q] * radii[q] || r2 < p.hsml()[j] * p.hsml()[j])) {
                    filtered.add(j);
                }
            }
            assertEquals(sphere, filtered, "query " + q);
        }
    }

    @Test
    void pseudoParticlesFlagTheirTasksInPairSearch() {
        int n = 3000;
        // DecomposedSet builds gas-free local stores, so the pseudo particles are tested with non-gas
        // particles: the tree walk and the flags do not depend on the type.
        Particles all = random(n, 0, 77);
        int[] idx = new int[n];
        for (int i = 0; i < n; i++) {
            idx[i] = i;
        }
        final int np = 3;
        List<DecomposedSet> ranks = ThreadCommunicator.map(np,
                c -> DecomposedSet.build(c, params, softening, all, idx));
        for (int r = 0; r < np; r++) {
            DecomposedSet s = ranks.get(r);
            TopLevel top = s.top();
            NeighbourSearch ngb = new NeighbourSearch(s.tree(), s.p());
            boolean[] flags = new boolean[np];
            int[] start = {s.tree().rootNode()};
            ngb.findPairs(0.5, 0.5, 0.5, 10.0, start, flags);
            assertEquals(-1, start[0]);
            for (int q = 0; q < np; q++) {
                boolean owns = top.lastOf(q) >= top.startOf(q);
                assertEquals(q != r && owns, flags[q], "rank " + r + " flag for task " + q);
            }
            assertFalse(flags[r]);
        }
    }

    @Test
    void overflowResumesWithoutClearBuf() {
        Particles p = randomGas(100, 100, 3);
        Octree t = single(p);
        NeighbourSearch ngb = new NeighbourSearch(t, p, 0.0, 8);
        double[] c = {0.5, 0.5, 0.5};
        double h = 0.3;
        Set<Integer> want = widenedCube(p, c, h);
        assertTrue(want.size() > 16, "enough candidates for several batches: " + want.size());
        int[] start = {t.rootNode()};
        Set<Integer> got = new TreeSet<>();
        int returned = 0;
        int batches = 0;
        do {
            int n = ngb.findPairs(c[0], c[1], c[2], h, start, null);
            if (batches == 0) {
                assertEquals(8, n, "a full list is returned at once, nothing is dropped");
            }
            assertTrue(n <= 8);
            batches++;
            returned += n;
            for (int i = 0; i < n; i++) {
                got.add(ngb.list()[i]);
            }
        } while (start[0] >= 0);
        assertTrue(batches > 1, "the search was resumed");
        assertEquals(want.size(), returned, "no candidate dropped, none repeated");
        assertEquals(want, got);
    }

    private static final double BOX = 100;

    /** Gas at x = 1 and x = 99 in a box of side 100, both at y = z = 50. */
    private static Particles acrossBoundary() {
        Particles p = Particles.allocate(2, 2);
        p.setCounts(2, 2);
        double[] x = {1, 99};
        for (int i = 0; i < 2; i++) {
            p.pos()[3 * i] = x[i];
            p.pos()[3 * i + 1] = 50;
            p.pos()[3 * i + 2] = 50;
            p.mass()[i] = 1.0;
            p.id()[i] = i + 1;
            p.hsml()[i] = 1;
        }
        return p;
    }

    private static Set<Integer> variable(NeighbourSearch ngb, Octree t, double[] c, double h) {
        int[] start = {t.rootNode()};
        int n = ngb.findVariable(c[0], c[1], c[2], h, start, null);
        assertEquals(-1, start[0]);
        Set<Integer> got = new TreeSet<>();
        for (int i = 0; i < n; i++) {
            got.add(ngb.list()[i]);
        }
        assertEquals(n, got.size(), "no duplicates");
        return got;
    }

    @Test
    void findVariableFindsNeighbourAcrossBoundary() {
        Particles p = acrossBoundary();
        Octree t = single(p);
        double[] c = {0.5, 50, 50};
        assertEquals(Set.of(0, 1), variable(new NeighbourSearch(t, p, BOX), t, c, 2));
        assertEquals(Set.of(0), variable(new NeighbourSearch(t, p, 0.0), t, c, 2));
    }

    @Test
    void findPairsFindsNeighbourAcrossBoundary() {
        Particles p = acrossBoundary();
        Octree t = single(p);
        double[] c = {0.5, 50, 50};
        assertEquals(Set.of(0, 1), pairs(new NeighbourSearch(t, p, BOX), t, c, 2));
        assertEquals(Set.of(0), pairs(new NeighbourSearch(t, p, 0.0), t, c, 2));
    }

    @Test
    void radiusOverHalfBoxListsEachParticleOnce() {
        Particles p = random(300, 200, 41);
        for (int i = 0; i < 3 * p.count(); i++) {
            p.pos()[i] *= BOX;
        }
        Octree t = single(p);
        NeighbourSearch ngb = new NeighbourSearch(t, p, BOX);
        double[] c = {0.5, 50, 99};
        // the helpers check that no index is repeated
        assertEquals(p.gasCount(), variable(ngb, t, c, 80).size());
        assertEquals(p.gasCount(), pairs(ngb, t, c, 80).size());
    }

    /** Distance along one axis to the nearest image in a unit box. */
    private static double image(double d) {
        return d - Math.rint(d);
    }

    private static boolean inPeriodicCube(Particles p, int i, double[] c, double h) {
        for (int k = 0; k < 3; k++) {
            if (Math.abs(image(p.pos()[3 * i + k] - c[k])) > h) {
                return false;
            }
        }
        return true;
    }

    private static boolean inPeriodicSphere(Particles p, int i, double[] c, double h) {
        double r2 = 0;
        for (int k = 0; k < 3; k++) {
            double d = image(p.pos()[3 * i + k] - c[k]);
            r2 += d * d;
        }
        return r2 < h * h;
    }

    @Test
    void periodicSearchesMatchBruteForce() {
        Particles p = randomGas(600, 400, 51);
        p.hsml()[17] = 0.4; // one wide kernel, found from far away only through hmax
        Octree t = single(p);
        NeighbourSearch ngb = new NeighbourSearch(t, p, 1.0);
        Random rnd = new Random(12);
        for (int q = 0; q < 200; q++) {
            double[] c = {rnd.nextDouble(), rnd.nextDouble(), rnd.nextDouble()};
            double h = 0.01 + 0.2 * rnd.nextDouble();
            Set<Integer> cube = new TreeSet<>();
            Set<Integer> widened = new TreeSet<>();
            for (int i = 0; i < p.gasCount(); i++) {
                if (inPeriodicCube(p, i, c, h)) {
                    cube.add(i);
                }
                if (inPeriodicCube(p, i, c, Math.max(p.hsml()[i], h))) {
                    widened.add(i);
                }
            }
            assertEquals(cube, variable(ngb, t, c, h), "variable, query " + q);
            assertEquals(widened, pairs(ngb, t, c, h), "pairs, query " + q);
        }
    }

    @Test
    void periodicOverflowClearsBufferWithTheNearestImage() {
        Particles p = random(100, 100, 3);
        Octree t = single(p);
        NeighbourSearch ngb = new NeighbourSearch(t, p, 1.0, 8);
        double[] c = {0.02, 0.98, 0.02};
        double h = 0.4;
        int[] start = {t.rootNode()};
        Set<Integer> got = new TreeSet<>();
        int batches = 0;
        do {
            int n = ngb.findVariable(c[0], c[1], c[2], h, start, null);
            batches++;
            for (int i = 0; i < n; i++) {
                int j = ngb.list()[i];
                if (inPeriodicSphere(p, j, c, h)) {
                    got.add(j);
                }
            }
        } while (start[0] >= 0);
        Set<Integer> want = new TreeSet<>();
        for (int i = 0; i < p.count(); i++) {
            if (inPeriodicSphere(p, i, c, h)) {
                want.add(i);
            }
        }
        assertTrue(batches > 1, "the search was resumed");
        assertTrue(want.size() > 8, "more neighbours than the list holds: " + want.size());
        assertEquals(want, got);
    }
}
