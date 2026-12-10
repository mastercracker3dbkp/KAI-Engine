package cl.mc3d.phoenix.gpu.cuda;

import java.lang.foreign.Arena;
import java.lang.foreign.FunctionDescriptor;
import java.lang.foreign.Linker;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.SymbolLookup;
import java.lang.foreign.ValueLayout;
import java.lang.invoke.MethodHandle;

/**
 * Minimal CUDA Driver API binding implemented only with the Java 25 FFM API.
 * No Phoenix JNI library, JNA dispatcher or CUDA toolkit runtime is required.
 * The NVIDIA display driver supplies nvcuda.dll/libcuda.so.1.
 */
final class PhoenixCudaDriver implements AutoCloseable {
    static final int CUDA_SUCCESS = 0;

    private static final ValueLayout.OfInt I32 = ValueLayout.JAVA_INT;
    private static final ValueLayout.OfLong I64 = ValueLayout.JAVA_LONG;
    private static final java.lang.foreign.AddressLayout PTR = ValueLayout.ADDRESS;

    private final Arena libraryArena;
    private final SymbolLookup symbols;
    private final Linker linker = Linker.nativeLinker();

    final MethodHandle cuInit;
    final MethodHandle cuDeviceGet;
    final MethodHandle cuDeviceGetName;
    final MethodHandle cuDriverGetVersion;
    final MethodHandle cuCtxCreate;
    final MethodHandle cuCtxDestroy;
    final MethodHandle cuCtxSetCurrent;
    final MethodHandle cuCtxSynchronize;
    final MethodHandle cuEventCreate;
    final MethodHandle cuEventRecord;
    final MethodHandle cuEventSynchronize;
    final MethodHandle cuEventElapsedTime;
    final MethodHandle cuEventDestroy;
    final MethodHandle cuMemGetInfo;
    final MethodHandle cuMemAlloc;
    final MethodHandle cuMemFree;
    final MethodHandle cuMemcpyHtoD;
    final MethodHandle cuMemcpyDtoH;
    final MethodHandle cuMemcpyDtoD;
    final MethodHandle cuMemcpyDtoDAsync;
    final MethodHandle cuModuleLoadData;
    final MethodHandle cuModuleUnload;
    final MethodHandle cuModuleGetFunction;
    final MethodHandle cuLaunchKernel;

    private PhoenixCudaDriver(Arena arena, SymbolLookup lookup) {
        libraryArena = arena;
        symbols = lookup;
        cuInit = fn("cuInit", FunctionDescriptor.of(I32, I32));
        cuDeviceGet = fn("cuDeviceGet", FunctionDescriptor.of(I32, PTR, I32));
        cuDeviceGetName = fn("cuDeviceGetName", FunctionDescriptor.of(I32, PTR, I32, I32));
        cuDriverGetVersion = fn("cuDriverGetVersion", FunctionDescriptor.of(I32, PTR));
        cuCtxCreate = fnEither("cuCtxCreate_v2", "cuCtxCreate",
                FunctionDescriptor.of(I32, PTR, I32, I32));
        cuCtxDestroy = fnEither("cuCtxDestroy_v2", "cuCtxDestroy",
                FunctionDescriptor.of(I32, PTR));
        cuCtxSetCurrent = fn("cuCtxSetCurrent", FunctionDescriptor.of(I32, PTR));
        cuCtxSynchronize = fn("cuCtxSynchronize", FunctionDescriptor.of(I32));
        cuEventCreate = fn("cuEventCreate", FunctionDescriptor.of(I32, PTR, I32));
        cuEventRecord = fn("cuEventRecord", FunctionDescriptor.of(I32, PTR, PTR));
        cuEventSynchronize = fn("cuEventSynchronize", FunctionDescriptor.of(I32, PTR));
        cuEventElapsedTime = fn("cuEventElapsedTime", FunctionDescriptor.of(I32, PTR, PTR, PTR));
        cuEventDestroy = fnEither("cuEventDestroy_v2", "cuEventDestroy", FunctionDescriptor.of(I32, PTR));
        cuMemGetInfo = fnEither("cuMemGetInfo_v2", "cuMemGetInfo",
                FunctionDescriptor.of(I32, PTR, PTR));
        cuMemAlloc = fnEither("cuMemAlloc_v2", "cuMemAlloc",
                FunctionDescriptor.of(I32, PTR, I64));
        cuMemFree = fnEither("cuMemFree_v2", "cuMemFree",
                FunctionDescriptor.of(I32, I64));
        cuMemcpyHtoD = fnEither("cuMemcpyHtoD_v2", "cuMemcpyHtoD",
                FunctionDescriptor.of(I32, I64, PTR, I64));
        cuMemcpyDtoH = fnEither("cuMemcpyDtoH_v2", "cuMemcpyDtoH",
                FunctionDescriptor.of(I32, PTR, I64, I64));
        cuMemcpyDtoD = fnEither("cuMemcpyDtoD_v2", "cuMemcpyDtoD",
                FunctionDescriptor.of(I32, I64, I64, I64));
        cuMemcpyDtoDAsync = fnEither("cuMemcpyDtoDAsync_v2", "cuMemcpyDtoDAsync",
                FunctionDescriptor.of(I32, I64, I64, I64, PTR));
        cuModuleLoadData = fn("cuModuleLoadData", FunctionDescriptor.of(I32, PTR, PTR));
        cuModuleUnload = fn("cuModuleUnload", FunctionDescriptor.of(I32, PTR));
        cuModuleGetFunction = fn("cuModuleGetFunction",
                FunctionDescriptor.of(I32, PTR, PTR, PTR));
        cuLaunchKernel = fn("cuLaunchKernel", FunctionDescriptor.of(I32,
                PTR, I32, I32, I32, I32, I32, I32, I32, PTR, PTR, PTR));
    }

    static PhoenixCudaDriver open() {
        Arena arena = Arena.ofShared();
        String os = System.getProperty("os.name", "").toLowerCase();
        String[] names = os.contains("win")
                ? new String[] { "nvcuda.dll", "nvcuda" }
                : new String[] { "libcuda.so.1", "cuda" };
        Throwable last = null;
        for (String name : names) {
            try {
                return new PhoenixCudaDriver(arena, SymbolLookup.libraryLookup(name, arena));
            } catch (Throwable failure) {
                last = failure;
            }
        }
        arena.close();
        throw new IllegalStateException("CUDA Driver library unavailable (tried "
                + String.join(", ", names) + ")", last);
    }

    private MethodHandle fn(String name, FunctionDescriptor descriptor) {
        MemorySegment address = symbols.find(name).orElseThrow(() ->
                new UnsatisfiedLinkError("CUDA symbol not found: " + name));
        return linker.downcallHandle(address, descriptor);
    }

    private MethodHandle fnEither(String preferred, String legacy,
            FunctionDescriptor descriptor) {
        MemorySegment address = symbols.find(preferred)
                .or(() -> symbols.find(legacy))
                .orElseThrow(() -> new UnsatisfiedLinkError(
                        "CUDA symbols not found: " + preferred + "/" + legacy));
        return linker.downcallHandle(address, descriptor);
    }

    static void check(int result, String operation) {
        if (result != CUDA_SUCCESS) {
            throw new IllegalStateException(operation + " failed: CUresult=" + result);
        }
    }

    @Override
    public void close() {
        libraryArena.close();
    }
}
