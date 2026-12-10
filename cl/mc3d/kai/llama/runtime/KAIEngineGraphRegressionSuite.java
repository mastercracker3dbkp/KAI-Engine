package cl.mc3d.kai.llama.runtime;

/** Portable graph regression gate; does not replace real GGUF/CUDA probes. */
public final class KAIEngineGraphRegressionSuite {
    private KAIEngineGraphRegressionSuite() { }
    public static void main(String[] args) {
        KAIModelGraphRuntimeSelfTest.main(args);
        KAIExecutionSessionSelfTest.main(args);
        KAITextGenerationRuntimeSelfTest.main(args);
        KAIMultimodalInputPlanSelfTest.main(args);
        KAINumericalGraphComparatorSelfTest.main(args);
        System.out.println("KAI_GRAPH_REGRESSION_SUITE PASS portable only; "
                + "real Qwen3-VL/Qwen3.5 GGUF, Java25 and GPU require external certification");
    }
}
