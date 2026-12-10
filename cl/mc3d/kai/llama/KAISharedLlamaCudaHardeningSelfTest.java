package cl.mc3d.kai.llama;

import java.nio.file.Files;
import java.nio.file.Path;

/** v6.42.0 structural regression for shared-runtime CUDA scope hardening. */
public final class KAISharedLlamaCudaHardeningSelfTest {
    public static void main(String[] args) throws Exception {
        Path source = locate();
        String text = Files.readString(source);
        int generate = text.indexOf("private String generateLocked");
        int entryGuard = text.indexOf("KAICudaPromptScopeGuard.assess", generate);
        int recoverBootstrap = text.indexOf("KAISharedLlamaRuntimePromptScope:", entryGuard);
        int entryPromote = text.indexOf("promoteIfCertified", recoverBootstrap);
        int context = text.indexOf("context = llama.initFromModel", entryPromote);
        int weights = text.indexOf("sharedWeightsForCudaPreload(model)", context);
        int mixed = text.indexOf("promoteMixedIfSupported", weights);
        int preload = text.indexOf("KAICudaQ4KRuntime.preload", mixed);
        int baseline = text.indexOf("measurementMark()", preload);
        int decode = text.indexOf("llama.decode(context, prefill)", baseline);
        check(generate >= 0 && entryGuard > generate, "missing prompt model-scope guard");
        check(recoverBootstrap > entryGuard, "scope recovery bootstrap must follow guard");
        check(entryPromote > recoverBootstrap, "prompt promotion must follow scope recovery");
        check(context > entryPromote, "context init order");
        check(weights > context && mixed > weights && preload > mixed, "mixed CUDA promotion/preload order");
        check(baseline > preload && decode > baseline, "measurement/decode order");

        int ownerGenerate = text.indexOf("boolean cudaScopeLocked = false;");
        int promptLock = text.indexOf("CUDA_PROMPT_SCOPE_LOCK.lock()", ownerGenerate);
        int callGenerate = text.indexOf("return generateLocked", promptLock);
        int unlock = text.indexOf("CUDA_PROMPT_SCOPE_LOCK.unlock()", callGenerate);
        check(ownerGenerate >= 0 && promptLock > ownerGenerate && callGenerate > promptLock && unlock > callGenerate,
                "GPU prompt must hold process-wide scope lock across generateLocked");

        int load = text.indexOf("static OwnerState load");
        int loadLock = text.indexOf("CUDA_PROMPT_SCOPE_LOCK.lock()", load);
        int loadBootstrap = text.indexOf("KAICudaProductionBootstrap.bootstrap", loadLock);
        int loadBind = text.indexOf("KAICudaQ4KRuntime.bindModelScope", loadBootstrap);
        int loadUnlock = text.indexOf("CUDA_PROMPT_SCOPE_LOCK.unlock()", loadBind);
        check(loadLock > load && loadBootstrap > loadLock && loadBind > loadBootstrap && loadUnlock > loadBind,
                "model load/failover bootstrap must be scope-locked");

        int unload = text.indexOf("void unloadResources()");
        int unloadLock = text.indexOf("CUDA_PROMPT_SCOPE_LOCK.lock()", unload);
        int scopeMatch = text.indexOf("modelScopeMatches(key.id())", unloadLock);
        int reset = text.indexOf("resetForNewModel()", scopeMatch);
        check(unloadLock > unload && scopeMatch > unloadLock && reset > scopeMatch,
                "unload must reset CUDA only for its active model scope");

        System.out.println("KAISharedLlamaCudaHardeningSelfTest PASS v6.42.0 "
                + "promptLock=true loadLock=true failoverSafe=true modelScope=true unloadSafe=true order=true");
    }

    private static Path locate() {
        Path[] candidates = {
            Path.of("src/cl/mc3d/kai/llama/KAISharedLlamaRuntime.java"),
            Path.of("cl/mc3d/kai/llama/KAISharedLlamaRuntime.java"),
            Path.of("/mnt/data/kai_v642_work/src/cl/mc3d/kai/llama/KAISharedLlamaRuntime.java")
        };
        for (Path p : candidates) if (Files.isRegularFile(p)) return p;
        throw new IllegalStateException("KAISharedLlamaRuntime.java not found");
    }

    private static void check(boolean ok, String message) {
        if (!ok) throw new AssertionError(message);
    }
}
