// SPDX-License-Identifier: GPL-3.0-or-later
// Derived from Gadget-2 (io.c: get_particles_in_block, get_bytes_per_blockelement,
// fill_Tab_IO_Labels), (c) 2005 Volker Springel.
package es.udc.gac.jgadget.io;

/** The data blocks of a snapshot file, in file order. All are float32 on disk except {@code ID} (int32). */
public enum Block {
    POS("POS ", 3),
    VEL("VEL ", 3),
    ID("ID  ", 1),
    MASS("MASS", 1),
    U("U   ", 1),
    RHO("RHO ", 1),
    HSML("HSML", 1);

    private final String label;
    private final int components;

    Block(String label, int components) {
        this.label = label;
        this.components = components;
    }

    /** The 4-character label of the format-2 block header. */
    public String label() {
        return label;
    }

    /** Values per particle. */
    public int components() {
        return components;
    }

    /** Bytes per particle on disk (4-byte floats or ints). */
    public int bytesPerParticle() {
        return 4 * components;
    }

    /**
     * Whether particles of the given type are stored in this block: POS, VEL and ID carry every type
     * with {@code npart>0}; MASS only types with {@code npart>0 && mass==0}; U, RHO and HSML only gas.
     */
    public boolean carries(GadgetHeader h, int type) {
        if (h.npart[type] <= 0) {
            return false;
        }
        return switch (this) {
            case POS, VEL, ID -> true;
            case MASS -> h.mass[type] == 0;
            case U, RHO, HSML -> type == 0;
        };
    }

    /** Number of particles stored in this block of a file with the given header. */
    public long count(GadgetHeader h) {
        long n = 0;
        for (int t = 0; t < 6; t++) {
            if (carries(h, t)) {
                n += h.npart[t];
            }
        }
        return n;
    }
}
