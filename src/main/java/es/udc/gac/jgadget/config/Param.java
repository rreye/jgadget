// SPDX-License-Identifier: GPL-3.0-or-later
// Ported from Gadget-2 (begrun.c, read_parameter_file), (c) 2005 Volker Springel.
package es.udc.gac.jgadget.config;

/**
 * The tags of a Gadget-2 parameter file, with their exact names and value
 * types, in the order of {@code read_parameter_file()} in Gadget-2.
 */
@SuppressWarnings("java:S115") // constant names are the Gadget-2 tag names
public enum Param {
    InitCondFile(ParamType.STRING),
    OutputDir(ParamType.STRING),
    SnapshotFileBase(ParamType.STRING),
    EnergyFile(ParamType.STRING),
    CpuFile(ParamType.STRING),
    InfoFile(ParamType.STRING),
    TimingsFile(ParamType.STRING),
    RestartFile(ParamType.STRING),
    ResubmitCommand(ParamType.STRING),
    OutputListFilename(ParamType.STRING),
    OutputListOn(ParamType.INT),
    Omega0(ParamType.REAL),
    OmegaBaryon(ParamType.REAL),
    OmegaLambda(ParamType.REAL),
    HubbleParam(ParamType.REAL),
    BoxSize(ParamType.REAL),
    PeriodicBoundariesOn(ParamType.INT),
    TimeOfFirstSnapshot(ParamType.REAL),
    CpuTimeBetRestartFile(ParamType.REAL),
    TimeBetStatistics(ParamType.REAL),
    TimeBegin(ParamType.REAL),
    TimeMax(ParamType.REAL),
    TimeBetSnapshot(ParamType.REAL),
    UnitVelocity_in_cm_per_s(ParamType.REAL),
    UnitLength_in_cm(ParamType.REAL),
    UnitMass_in_g(ParamType.REAL),
    TreeDomainUpdateFrequency(ParamType.REAL),
    ErrTolIntAccuracy(ParamType.REAL),
    ErrTolTheta(ParamType.REAL),
    ErrTolForceAcc(ParamType.REAL),
    MinGasHsmlFractional(ParamType.REAL),
    MaxSizeTimestep(ParamType.REAL),
    MinSizeTimestep(ParamType.REAL),
    MaxRMSDisplacementFac(ParamType.REAL),
    ArtBulkViscConst(ParamType.REAL),
    CourantFac(ParamType.REAL),
    DesNumNgb(ParamType.REAL),
    MaxNumNgbDeviation(ParamType.REAL),
    ComovingIntegrationOn(ParamType.INT),
    ICFormat(ParamType.INT),
    SnapFormat(ParamType.INT),
    NumFilesPerSnapshot(ParamType.INT),
    NumFilesWrittenInParallel(ParamType.INT),
    ResubmitOn(ParamType.INT),
    TypeOfTimestepCriterion(ParamType.INT),
    TypeOfOpeningCriterion(ParamType.INT),
    TimeLimitCPU(ParamType.REAL),
    SofteningHalo(ParamType.REAL),
    SofteningDisk(ParamType.REAL),
    SofteningBulge(ParamType.REAL),
    SofteningGas(ParamType.REAL),
    SofteningStars(ParamType.REAL),
    SofteningBndry(ParamType.REAL),
    SofteningHaloMaxPhys(ParamType.REAL),
    SofteningDiskMaxPhys(ParamType.REAL),
    SofteningBulgeMaxPhys(ParamType.REAL),
    SofteningGasMaxPhys(ParamType.REAL),
    SofteningStarsMaxPhys(ParamType.REAL),
    SofteningBndryMaxPhys(ParamType.REAL),
    BufferSize(ParamType.INT),
    PartAllocFactor(ParamType.REAL),
    TreeAllocFactor(ParamType.REAL),
    GravityConstantInternal(ParamType.REAL),
    InitGasTemp(ParamType.REAL),
    MinGasTemp(ParamType.REAL);

    private final ParamType type;

    Param(ParamType type) {
        this.type = type;
    }

    public ParamType type() {
        return type;
    }
}
