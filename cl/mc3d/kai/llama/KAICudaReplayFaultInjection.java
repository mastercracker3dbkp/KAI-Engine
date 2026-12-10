package cl.mc3d.kai.llama;

/** V6.32.0 deterministic fault-injection surface; disabled by default. */
final class KAICudaReplayFaultInjection {
    private KAICudaReplayFaultInjection() { }
    static boolean enabled(){return KAICudaExecutionPolicy.replayFaultInjectionEnabled();}
    static int layer(){return Math.max(0,Integer.getInteger("kai.cuda.replay.faultInjection.layer",14));}
    static String phase(){return System.getProperty("kai.cuda.replay.faultInjection.phase","POST_ATTN_O");}
    static boolean shouldFail(int layer,String phase){return enabled() && layer==layer() && phase().equalsIgnoreCase(phase);}
    static String authority(){return enabled()?"TEST_ONLY_ENABLED":"TEST_ONLY_DISABLED_V6.32.0";}
}
