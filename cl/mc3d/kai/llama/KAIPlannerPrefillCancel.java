package cl.mc3d.kai.llama;

import java.util.concurrent.CancellationException;

/** Narrow cooperative cancellation gate for local Task Builder planning only. */
final class KAIPlannerPrefillCancel {
    private KAIPlannerPrefillCancel() { }
    static boolean active() {
        return System.getProperty("kai.taskbuilder.planner.activeRequest", "").startsWith("planner-");
    }
    static void check() {
        String active = System.getProperty("kai.taskbuilder.planner.activeRequest", "");
        if (!active.startsWith("planner-")) return;
        if (active.equals(System.getProperty("kai.taskbuilder.planner.cancelRequest", ""))) {
            throw new CancellationException("KAI_PLANNER_CANCELLED_BY_USER: " + active);
        }
        if (Thread.currentThread().isInterrupted()) {
            throw new CancellationException("KAI_PLANNER_WORKER_INTERRUPTED");
        }
    }
}
