package cl.mc3d.kai;

/** Headless certification for v6.48.0 protected host-memory budgeting. */
public final class KAINodeMemoryPolicySelfTest {
    private KAINodeMemoryPolicySelfTest() { }

    public static void main(String[] args) {
        String sys = System.getProperty("kai.model.ram.systemReserveBytes");
        String op = System.getProperty("kai.model.ram.operationalReserveBytes");
        String em = System.getProperty("kai.model.ram.emergencyReserveBytes");
        String safe = System.getProperty("kai.model.ram.safetyMarginBytes");
        try {
            System.setProperty("kai.model.ram.systemReserveBytes", "100");
            System.setProperty("kai.model.ram.operationalReserveBytes", "200");
            System.setProperty("kai.model.ram.emergencyReserveBytes", "50");
            System.setProperty("kai.model.ram.safetyMarginBytes", "25");
            KAINodeMemoryPolicy p = KAINodeMemoryPolicy.forRam(new KAIRamInfo(true, 600, 1_000, "TEST"));
            check(p.totalReserveBytes() == 375L, "reserve total");
            check(p.modelBudgetBytes() == 625L, "model budget");
            check(p.admissionTargetBytes(200L) == 575L, "admission target");
            check(p.protectedFreeBytes() == 375L, "protected free");
            System.out.println("[KAI-NODE-MEMORY-POLICY-SELFTEST] PASS version=" + KAIVersion.VERSION);
        } finally {
            restore("kai.model.ram.systemReserveBytes", sys);
            restore("kai.model.ram.operationalReserveBytes", op);
            restore("kai.model.ram.emergencyReserveBytes", em);
            restore("kai.model.ram.safetyMarginBytes", safe);
        }
    }

    private static void check(boolean ok, String what) { if (!ok) throw new AssertionError(what); }
    private static void restore(String k, String v) { if (v == null) System.clearProperty(k); else System.setProperty(k, v); }
}
