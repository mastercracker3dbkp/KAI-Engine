package cl.mc3d.kai.tests;

import cl.mc3d.kai.KAIStandaloneTestScope;
import java.util.concurrent.atomic.AtomicReference;

/** Dependency-free regression for the test-only, thread-local execution policy. */
public final class KAIStandaloneTestScopeSelfTest {
    private KAIStandaloneTestScopeSelfTest() { }
    public static void main(String[] args) throws Exception {
        assertMode(false, "initial");
        try (KAIStandaloneTestScope outer = KAIStandaloneTestScope.enter()) {
            assertMode(true, "entered");
            AtomicReference<Throwable> failure = new AtomicReference<>();
            Thread unrelated = new Thread(() -> {
                try { assertMode(false, "unrelated thread"); }
                catch (Throwable t) { failure.set(t); }
            }, "kai-test-scope-isolation");
            unrelated.start();
            unrelated.join();
            if (failure.get() != null) throw new AssertionError("thread isolation", failure.get());
            try (KAIStandaloneTestScope nested = KAIStandaloneTestScope.enter()) {
                assertMode(true, "nested");
            }
            assertMode(true, "restored outer");
        }
        assertMode(false, "after close");
        System.out.println("PASS KAIStandaloneTestScopeSelfTest");
    }
    private static void assertMode(boolean expected, String phase) {
        if (KAIStandaloneTestScope.active() != expected)
            throw new AssertionError(phase + ": expected standalone=" + expected);
    }
}
