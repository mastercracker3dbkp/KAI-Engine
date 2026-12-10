package cl.mc3d.kai;

import java.lang.foreign.Arena;
import java.lang.foreign.FunctionDescriptor;
import java.lang.foreign.Linker;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.SymbolLookup;
import java.lang.foreign.ValueLayout;
import java.lang.invoke.MethodHandle;
import java.util.Locale;

/**
 * Windows x64 commit-headroom probe. MEMORYSTATUSEX.ullAvailPageFile is the
 * remaining amount that THIS PROCESS can commit, not merely free physical RAM
 * or the size of the pagefile. No JNI/JNA or external library is required.
 *
 * An unavailable result is never interpreted as unlimited memory.
 */
public final class KAIWindowsCommitMemoryProbe {
    private static final int MEMORYSTATUSEX_BYTES = 64;
    private static final long OFFSET_TOTAL_COMMIT_LIMIT = 24L;
    private static final long OFFSET_AVAILABLE_TO_COMMIT = 32L;

    private KAIWindowsCommitMemoryProbe() { }

    public record CommitHeadroom(boolean available, long freeCommitBytes,
                                 long processCommitLimitBytes, String reason) { }

    public static CommitHeadroom query() {
        if (!System.getProperty("os.name", "").toLowerCase(Locale.ROOT).contains("windows")
                || !"amd64".equalsIgnoreCase(System.getProperty("os.arch", ""))) {
            return new CommitHeadroom(false, 0L, 0L, "NOT_WINDOWS_X64");
        }
        try (Arena arena = Arena.ofConfined()) {
            SymbolLookup kernel32 = SymbolLookup.libraryLookup("kernel32.dll", arena);
            MemorySegment symbol = kernel32.find("GlobalMemoryStatusEx")
                    .orElseThrow(() -> new IllegalStateException("GlobalMemoryStatusEx unavailable"));
            MethodHandle call = Linker.nativeLinker().downcallHandle(symbol,
                    FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS));
            // MEMORYSTATUSEX is 64 bytes on Windows x64 (DWORD, DWORD, 7 ULONGLONGs).
            MemorySegment status = arena.allocate(MEMORYSTATUSEX_BYTES, 8L);
            status.set(ValueLayout.JAVA_INT, 0L, MEMORYSTATUSEX_BYTES);
            int succeeded = (int) call.invokeExact(status);
            if (succeeded == 0) return new CommitHeadroom(false, 0L, 0L, "GLOBAL_MEMORY_STATUS_FAILED");
            long freeCommit = status.get(ValueLayout.JAVA_LONG, OFFSET_AVAILABLE_TO_COMMIT);
            long limit = status.get(ValueLayout.JAVA_LONG, OFFSET_TOTAL_COMMIT_LIMIT);
            if (limit <= 0L || freeCommit < 0L || freeCommit > limit) {
                return new CommitHeadroom(false, 0L, 0L, "INVALID_COMMIT_COUNTERS");
            }
            return new CommitHeadroom(true, freeCommit, limit, "GLOBAL_MEMORY_STATUS_EX");
        } catch (Throwable failure) {
            // FFM may be denied by the caller's native-access policy; keep the
            // pre-existing conservative admission behavior in that case.
            return new CommitHeadroom(false, 0L, 0L,
                    "COMMIT_PROBE_UNAVAILABLE:" + failure.getClass().getSimpleName());
        }
    }
}
