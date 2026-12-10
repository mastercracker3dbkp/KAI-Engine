package cl.mc3d.kai.llama;

/** V6.32.0 accelerated Q2_K attention Q/K production status surface. */
public final class KAICudaQ2QKSpecializedPlan {
    private KAICudaQ2QKSpecializedPlan() { }
    public static boolean ready(){return true;}
    public static boolean active(){return Boolean.getBoolean("kai.cuda.q2k.qk.production.q.selected")||Boolean.getBoolean("kai.cuda.q2k.qk.production.k.selected");}
    public static String roles(){return "ATTN_Q_AND_ATTN_K_INDEPENDENT_FRESH_AB_PRODUCTION";}
    public static String authority(){return "Q2_QK_V2A64_FRESH_NUMERICAL_PLUS_GE10PCT_MODEL_WIDE_V6.32.0";}
}
