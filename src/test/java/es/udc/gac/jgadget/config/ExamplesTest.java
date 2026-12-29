// SPDX-License-Identifier: GPL-3.0-or-later
package es.udc.gac.jgadget.config;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Map;
import java.util.Set;
import java.util.stream.Collectors;
import java.util.stream.Stream;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;

/**
 * Checks the cases of {@code examples/} without running them. Their paths are relative to the root of the
 * repository, which is the working directory of the tests.
 */
class ExamplesTest {

    private static final Path EXAMPLES = Path.of("examples");

    /** The initial conditions of this case are not in the repository: the user downloads them (README.md). */
    private static final String WITHOUT_ICS = "cluster";

    /** The cases and the {@link BuildOptions#canonical() canonical} text of their options. */
    private static final Map<String, String> OPTIONS = Map.of(
            "cluster", "PMGRID=128 ENLARGEREGION=1.2 UNEQUALSOFTENINGS",
            "galaxy", "UNEQUALSOFTENINGS",
            "gassphere", "",
            "lcdm_gas", "PERIODIC PMGRID=128");

    static Set<String> cases() {
        return OPTIONS.keySet();
    }

    @Test
    void theParameterFilesAreThoseOfTheCases() throws IOException {
        try (Stream<Path> files = Files.list(EXAMPLES)) {
            Set<String> found = files.map(f -> f.getFileName().toString())
                    .filter(n -> n.endsWith(".param"))
                    .map(n -> n.substring(0, n.length() - ".param".length()))
                    .collect(Collectors.toSet());
            assertEquals(cases(), found);
        }
    }

    @ParameterizedTest
    @MethodSource("cases")
    void everyExampleIsConsistent(String name) throws Exception {
        Parameters params = ParameterFile.parse(EXAMPLES.resolve(name + ".param"));
        Path config = EXAMPLES.resolve(name + ".config");
        BuildOptions options = Files.exists(config) ? BuildOptions.parse(config) : BuildOptions.none();
        assertEquals(OPTIONS.get(name), options.canonical());

        params.validate(8);
        options.checkConsistency(params);

        if (params.getInt(Param.OutputListOn) != 0) {
            OutputList.read(Path.of(params.getString(Param.OutputListFilename)));
        }
        String ics = params.getString(Param.InitCondFile);
        if (name.equals(WITHOUT_ICS)) {
            assertEquals("examples/ics/cluster_littleendian.dat", ics);
        } else {
            assertTrue(Files.isRegularFile(Path.of(ics)), "no initial conditions " + ics);
        }
    }
}
