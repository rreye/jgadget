// SPDX-License-Identifier: GPL-3.0-or-later
package es.udc.gac.jgadget.fft;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assertions.fail;

import java.io.File;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Comparator;
import java.util.stream.Stream;

import org.junit.jupiter.api.Test;

import es.udc.gac.jgadget.comm.ByteView;

/**
 * Runs {@link FftRun} on FastMPJ (smdev) through {@code bin/jgadget} for several process counts and
 * checks that the FFTDUMP1 dumps, reassembled by global position, do not depend on the process count.
 * The 4x4x4 grid leaves some ranks without slabs at np = 3 and np = 8.
 */
class FftIT {

    private static final int[] NPS = {1, 2, 3, 4, 8};
    private static final int[][] GRIDS = {{16, 8, 4}, {8, 8, 8}, {4, 4, 4}};

    /** The reassembled data of one launch. */
    private record Assembled(double[] forward, double[] inverse) {
    }

    @Test
    void bitIdenticalAcrossNp() throws Exception {
        String fmpjHome = System.getenv("FMPJ_HOME");
        assertTrue(fmpjHome != null && !fmpjHome.isEmpty(), "FMPJ_HOME must be set to run the it profile");
        for (int[] g : GRIDS) {
            int nx = g[0];
            int ny = g[1];
            int nz = g[2];
            Assembled reference = null;
            for (int np : NPS) {
                Path dir = Files.createTempDirectory("fftit-");
                try {
                    launch(np, nx, ny, nz, dir);
                    Assembled a = assemble(dir, nx, ny, nz, np);
                    String what = nx + "x" + ny + "x" + nz + " np=" + np;
                    if (np == 1) {
                        reference = a;
                        checkSanity(a, nx, ny, nz, what);
                    } else {
                        assertBitIdentical(reference.forward(), a.forward(), "forward " + what);
                        assertBitIdentical(reference.inverse(), a.inverse(), "inverse " + what);
                    }
                } finally {
                    deleteTree(dir);
                }
            }
        }
    }

    private static void launch(int np, int nx, int ny, int nz, Path dir) throws Exception {
        File root = new File(System.getProperty("user.dir"));
        ProcessBuilder pb = new ProcessBuilder(new File(root, "bin/jgadget").getPath(), String.valueOf(np),
                String.valueOf(nx), String.valueOf(ny), String.valueOf(nz), dir.toString());
        pb.environment().put("JGADGET_MAIN", "es.udc.gac.jgadget.fft.FftRun");
        pb.environment().put("JGADGET_CP", new File(root, "target/test-classes").getPath());
        pb.redirectErrorStream(true);
        // the output goes to a file, so a hung launcher cannot block a read: waitFor's timeout always applies
        File log = File.createTempFile("fftit-", ".log");
        try {
            pb.redirectOutput(log);
            Process p = pb.start();
            if (!p.waitFor(120, java.util.concurrent.TimeUnit.SECONDS)) {
                p.descendants().forEach(ProcessHandle::destroyForcibly);
                p.destroyForcibly();
                fail("launcher timed out after 120 s (np=" + np + "):\n"
                        + Files.readString(log.toPath(), StandardCharsets.UTF_8));
            }
            assertEquals(0, p.exitValue(), "np=" + np + ":\n" + Files.readString(log.toPath(), StandardCharsets.UTF_8));
        } finally {
            Files.deleteIfExists(log.toPath());
        }
    }

    private static Assembled assemble(Path dir, int nx, int ny, int nz, int np) throws IOException {
        int nzc = nz / 2 + 1;
        double[] forward = new double[ny * nx * nzc * 2];
        double[] inverse = new double[nx * ny * nz];
        boolean[] fwdSeen = new boolean[ny];
        boolean[] invSeen = new boolean[nx];
        for (int rank = 0; rank < np; rank++) {
            Path file = dir.resolve("fft_" + nx + "_" + ny + "_" + nz + "." + rank);
            assertTrue(Files.exists(file), "missing dump " + file.getFileName());
            byte[] b = Files.readAllBytes(file);
            int nl = 0;
            while (b[nl] != '\n') {
                nl++;
            }
            String[] h = new String(b, 0, nl, StandardCharsets.US_ASCII).split(" ");
            assertEquals(11, h.length, "header fields");
            assertEquals("FFTDUMP1", h[0]);
            int[] v = new int[10];
            for (int i = 0; i < 10; i++) {
                v[i] = Integer.parseInt(h[i + 1]);
            }
            String who = "rank " + rank + " of " + np + " (" + nx + "x" + ny + "x" + nz + ")";
            assertEquals(nx, v[0], who);
            assertEquals(ny, v[1], who);
            assertEquals(nz, v[2], who);
            assertEquals(np, v[3], who);
            assertEquals(rank, v[4], who);
            int localNx = v[5];
            int localXStart = v[6];
            int localNy = v[7];
            int localYStart = v[8];
            SlabLayout.Range rx = SlabLayout.range(nx, rank, np);
            SlabLayout.Range ry = SlabLayout.range(ny, rank, np);
            assertEquals(rx.local(), localNx, "local_nx, " + who);
            assertEquals(rx.start(), localXStart, "local_x_start, " + who);
            assertEquals(ry.local(), localNy, "local_ny, " + who);
            assertEquals(ry.start(), localYStart, "local_y_start, " + who);
            int nfwd = localNy * nx * nzc * 2;
            int ninv = localNx * ny * nz;
            assertEquals(nl + 1 + 8L * (nfwd + ninv), b.length, "file length, " + who);
            int off = nl + 1;
            // forward part: complex (yl, x, k) -> global (localYStart + yl, x, k)
            for (int i = 0; i < nfwd; i++) {
                forward[localYStart * nx * nzc * 2 + i] = ByteView.getDouble(b, off + 8 * i);
            }
            off += 8 * nfwd;
            for (int i = 0; i < ninv; i++) {
                inverse[localXStart * ny * nz + i] = ByteView.getDouble(b, off + 8 * i);
            }
            for (int yl = 0; yl < localNy; yl++) {
                assertTrue(!fwdSeen[localYStart + yl], "y plane written twice");
                fwdSeen[localYStart + yl] = true;
            }
            for (int xl = 0; xl < localNx; xl++) {
                assertTrue(!invSeen[localXStart + xl], "x plane written twice");
                invSeen[localXStart + xl] = true;
            }
        }
        for (boolean s : fwdSeen) {
            assertTrue(s, "a y plane is not covered by the dumps, np=" + np);
        }
        for (boolean s : invSeen) {
            assertTrue(s, "an x plane is not covered by the dumps, np=" + np);
        }
        return new Assembled(forward, inverse);
    }

    private static void checkSanity(Assembled a, int nx, int ny, int nz, String what) {
        double maxFwd = 0;
        for (double d : a.forward()) {
            assertTrue(!Double.isNaN(d) && !Double.isInfinite(d), "non-finite forward value, " + what);
            maxFwd = Math.max(maxFwd, Math.abs(d));
        }
        assertTrue(maxFwd > 1e-3, "forward output is trivially zero, " + what);
        double maxIn = 0;
        for (int i = 0; i < nx * ny * nz; i++) {
            maxIn = Math.max(maxIn, Math.abs(FftTestData.input(nx, ny, nz, i)));
        }
        double scale = (double) nx * ny * nz;
        double maxErr = 0;
        for (int i = 0; i < nx * ny * nz; i++) {
            double d = a.inverse()[i];
            assertTrue(!Double.isNaN(d), "NaN in the inverse output, " + what);
            maxErr = Math.max(maxErr, Math.abs(d / scale - FftTestData.input(nx, ny, nz, i)));
        }
        assertTrue(maxErr <= 1e-13 * maxIn, "round trip error " + maxErr + " relative to " + maxIn + ", " + what);
    }

    private static void assertBitIdentical(double[] expected, double[] actual, String what) {
        assertEquals(expected.length, actual.length, what + ": length");
        for (int i = 0; i < expected.length; i++) {
            if (Double.doubleToRawLongBits(expected[i]) != Double.doubleToRawLongBits(actual[i])) {
                fail(what + ": first difference at flat index " + i + ": " + expected[i] + " vs " + actual[i]);
            }
        }
    }

    private static void deleteTree(Path dir) throws IOException {
        try (Stream<Path> s = Files.walk(dir)) {
            s.sorted(Comparator.reverseOrder()).forEach(p -> p.toFile().delete());
        }
    }
}
