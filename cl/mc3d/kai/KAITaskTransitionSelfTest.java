package cl.mc3d.kai;

import java.nio.file.Files;
import java.nio.file.Path;

/** Portable directory-transition test; Windows held-handle behavior requires Windows. */
public final class KAITaskTransitionSelfTest {
    private KAITaskTransitionSelfTest() { }
    public static void main(String[] args) throws Exception {
        String previousHome=System.getProperty("kai.home");
        String previousInstance=System.getProperty("kai.instance.id");
        Path root=Files.createTempDirectory("kai-task-transition-");
        try {
            System.setProperty("kai.home",root.toString());
            System.setProperty("kai.instance.id","transition-test");
            Path source=Files.createTempFile(root,"input",".txt");
            Files.writeString(source,"sample");
            KAITask first=KAITask.create(KAIHome.taskHome(KAITaskState.INBOX,"case1"),
                    "case1","test","txt",source);
            KAITask after=KAITaskManager.markFailed(first,"original failure");
            require(after.state()==KAITaskState.FAILED && Files.isRegularFile(
                    after.outputHome().resolve("error.txt")),"failed state persisted");
            require(!Files.exists(KAIHome.taskHome(KAITaskState.INBOX,"case1")),"source moved exactly once");
            require(KAITaskManager.markFailed(after,"should not overwrite")==after,
                    "repeat failed transition returns same task");
            require(Files.readString(after.outputHome().resolve("error.txt")).equals("original failure"),
                    "repeat transition did not overwrite original error");
            KAITask other=KAITask.create(KAIHome.taskHome(KAITaskState.INBOX,"case2"),
                    "case2","test","txt",source);
            Files.createDirectories(KAIHome.taskHome(KAITaskState.FAILED,"case2"));
            boolean failed=false;
            try { KAITaskManager.markFailed(other,"filesystem conflict"); }
            catch (java.nio.file.FileAlreadyExistsException expected) { failed=true; }
            require(failed && other.state()==KAITaskState.INBOX && Files.isRegularFile(
                    other.outputHome().resolve("error.txt")), "target collision leaves source recoverable");
            System.out.println("[KAI-TASK-TRANSITION] PASS 5 checks (POSIX path only)");
        } finally {
            if(previousHome==null)System.clearProperty("kai.home");
            else System.setProperty("kai.home",previousHome);
            if(previousInstance==null)System.clearProperty("kai.instance.id");
            else System.setProperty("kai.instance.id",previousInstance);
            try (var paths=Files.walk(root)) {
                paths.sorted(java.util.Comparator.reverseOrder()).forEach(p->{
                    try {Files.deleteIfExists(p);} catch(java.io.IOException ignored) { }
                });
            }
        }
    }
    private static void require(boolean ok,String detail) {
        if(!ok) throw new AssertionError(detail);
    }
}
