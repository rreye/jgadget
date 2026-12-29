// SPDX-License-Identifier: GPL-3.0-or-later
package es.udc.gac.jgadget.config;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

import es.udc.gac.jgadget.TestResources;
import java.nio.file.Files;
import java.nio.file.Path;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

class OutputListTest {

    @Test
    void readsLcdmList() throws Exception {
        double[] t = OutputList.read(TestResources.path("params/outputs_lcdm_gas.txt"));
        assertArrayEquals(new double[] {0.166667, 0.25, 0.333333, 0.5, 1.0}, t);
    }

    @Test
    void rejectsMoreThanMaximum(@TempDir Path tmp) throws Exception {
        Path f = tmp.resolve("long.txt");
        StringBuilder sb = new StringBuilder();
        for (int i = 0; i <= OutputList.MAX_LENGTH; i++) {
            sb.append(0.001 * (i + 1)).append('\n');
        }
        Files.writeString(f, sb);
        assertThrows(ParameterException.class, () -> OutputList.read(f));
    }
}
