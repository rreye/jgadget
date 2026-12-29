// SPDX-License-Identifier: GPL-3.0-or-later
package es.udc.gac.jgadget.domain;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

import es.udc.gac.jgadget.TestResources;
import es.udc.gac.jgadget.comm.ThreadCommunicator;
import es.udc.gac.jgadget.config.Param;
import es.udc.gac.jgadget.config.ParameterFile;
import es.udc.gac.jgadget.io.IcLoader;
import es.udc.gac.jgadget.particles.Particles;
import java.util.List;
import org.junit.jupiter.api.Test;

class DomainExtentTest {

    private static Particles galaxy() throws Exception {
        return IcLoader.load(ParameterFile.parse(TestResources.path("params/galaxy.param"))
                        .withOverride(Param.InitCondFile,
                                TestResources.path("ics/galaxy_littleendian.dat").toString()))
                .particles();
    }

    /** Particles lo..hi-1 of {@code all}, positions only. */
    private static Particles slice(double[] pos, int lo, int hi) {
        Particles p = Particles.allocate(Math.max(hi - lo, 1), 0);
        p.setCounts(hi - lo, 0);
        System.arraycopy(pos, 3 * lo, p.pos(), 0, 3 * (hi - lo));
        return p;
    }

    private static Particles box(double[]... pts) {
        Particles p = Particles.allocate(pts.length, 0);
        p.setCounts(pts.length, 0);
        for (int i = 0; i < pts.length; i++) {
            System.arraycopy(pts[i], 0, p.pos(), 3 * i, 3);
        }
        return p;
    }

    private static DomainExtent single(Particles p) {
        return ThreadCommunicator.map(1, c -> DomainExtent.find(c, p)).get(0);
    }

    @Test
    void len1001TimesMaxExtent() {
        DomainExtent e = single(box(new double[] {0, 0, 0}, new double[] {2, 1, 1}));
        assertEquals(2 * 1.001, e.len());
        assertArrayEquals(new double[] {1, 0.5, 0.5}, e.center());
        assertEquals(1.0 / e.len() * 262144.0, e.fac());
        assertArrayEquals(new double[] {1 - 0.5 * e.len(), 0.5 - 0.5 * e.len(), 0.5 - 0.5 * e.len()}, e.corner());
    }

    @Test
    void sameForAnyNp() throws Exception {
        double[] pos = galaxy().pos();
        int n = galaxy().count();
        DomainExtent ref = null;
        for (int np : new int[] {1, 2, 3, 8}) {
            List<DomainExtent> r = ThreadCommunicator.map(np, c -> {
                int lo = (int) ((long) n * c.rank() / np);
                int hi = (int) ((long) n * (c.rank() + 1) / np);
                return DomainExtent.find(c, slice(pos, lo, hi));
            });
            for (DomainExtent e : r) {
                if (ref == null) {
                    ref = e;
                }
                assertEquals(Double.doubleToLongBits(ref.len()), Double.doubleToLongBits(e.len()));
                assertEquals(Double.doubleToLongBits(ref.fac()), Double.doubleToLongBits(e.fac()));
                assertArrayEquals(ref.center(), e.center());
                assertArrayEquals(ref.corner(), e.corner());
            }
        }
    }

    @Test
    void emptyRankWorks() {
        double[] pts = {0, 0, 0, 2, 1, 1, 1, 1, 1};
        List<DomainExtent> r = ThreadCommunicator.map(3, c -> {
            int lo = c.rank() == 1 ? 0 : (c.rank() == 0 ? 0 : 1);
            int hi = c.rank() == 1 ? 0 : (c.rank() == 0 ? 1 : 3);
            return DomainExtent.find(c, slice(pts, lo, hi));
        });
        for (DomainExtent e : r) {
            assertEquals(2 * 1.001, e.len());
            assertArrayEquals(new double[] {1, 0.5, 0.5}, e.center());
        }
    }

    @Test
    void cornerParticleHasKeyZero() {
        Particles p = box(new double[] {0, 0, 0}, new double[] {2, 1, 1});
        DomainExtent e = single(p);
        // a particle placed exactly on the corner maps to cell (0,0,0)
        double[] pos = e.corner();
        assertEquals(0L, e.keyOf(pos, 0));
        long[] out = new long[2];
        e.keys(p, 2, out);
        assertEquals(PeanoKey.key(
                (int) ((0 - e.corner()[0]) * e.fac()),
                (int) ((0 - e.corner()[1]) * e.fac()),
                (int) ((0 - e.corner()[2]) * e.fac()), PeanoKey.BITS), out[0]);
    }

    @Test
    void negativeOffsetsTruncateTowardZero() {
        DomainExtent e = single(box(new double[] {0, 0, 0}, new double[] {2, 1, 1}));
        double[] c = e.corner();
        double[] pos = {c[0] - 0.5 / e.fac(), c[1] - 0.5 / e.fac(), c[2] - 0.5 / e.fac()};
        assertEquals(0L, e.keyOf(pos, 0));
    }

    @Test
    void maxParticleBelowCells() {
        Particles p = box(new double[] {0, 0, 0}, new double[] {2, 1, 1});
        DomainExtent e = single(p);
        long[] out = new long[2];
        e.keys(p, 2, out);
        assertTrue(out[1] >= 0 && out[1] < PeanoKey.CELLS);
        assertEquals(e.keyOf(p.pos(), 1), out[1]);
    }
}
