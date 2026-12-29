// SPDX-License-Identifier: GPL-3.0-or-later
package es.udc.gac.jgadget.comm;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assertions.fail;

import java.io.File;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.util.concurrent.TimeUnit;

import org.junit.jupiter.api.Test;

/** Runs {@link CommSmoke} on four ranks under FastMPJ (smdev) through {@code bin/jgadget}. */
class CommIT {

    private static final int NP = 4;

    @Test
    void smokeOnFourRanks() throws Exception {
        String fmpjHome = System.getenv("FMPJ_HOME");
        assertTrue(fmpjHome != null && !fmpjHome.isEmpty(), "FMPJ_HOME must be set to run the it profile");
        File root = new File(System.getProperty("user.dir"));
        ProcessBuilder pb = new ProcessBuilder(new File(root, "bin/jgadget").getPath(), String.valueOf(NP));
        pb.environment().put("JGADGET_MAIN", "es.udc.gac.jgadget.comm.CommSmoke");
        pb.environment().put("JGADGET_CP", new File(root, "target/test-classes").getPath());
        pb.redirectErrorStream(true);
        // the output goes to a file, so a hung launcher cannot block a read: waitFor's timeout always applies
        File log = File.createTempFile("commit-", ".log");
        log.deleteOnExit();
        pb.redirectOutput(log);
        Process p = pb.start();
        if (!p.waitFor(60, TimeUnit.SECONDS)) {
            p.descendants().forEach(ProcessHandle::destroyForcibly);
            p.destroyForcibly();
            fail("launcher timed out after 60 s:\n" + Files.readString(log.toPath(), StandardCharsets.UTF_8));
        }
        String out = Files.readString(log.toPath(), StandardCharsets.UTF_8);
        assertEquals(0, p.exitValue(), out);
        for (String line : new String[] {"allreduce ok", "sendrecv xor ok", "sendrecv doubles ok", "allgatherv ok", "bcast ok"}) {
            assertEquals(NP, count(out, line), "occurrences of '" + line + "' in:\n" + out);
        }
    }

    private static int count(String text, String needle) {
        int n = 0;
        for (int i = text.indexOf(needle); i >= 0; i = text.indexOf(needle, i + needle.length())) {
            n++;
        }
        return n;
    }
}
