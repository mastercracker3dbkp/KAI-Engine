package cl.mc3d.kai.video;

import java.awt.image.BufferedImage;
import java.awt.image.DataBufferInt;
import java.io.IOException;
import java.lang.foreign.Arena;
import java.lang.foreign.FunctionDescriptor;
import java.lang.foreign.Linker;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.SymbolLookup;
import java.lang.foreign.ValueLayout;
import java.lang.invoke.MethodHandle;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Locale;
import java.util.UUID;

/**
 * Native Windows Media Foundation Source Reader backend. Java 25 Panama/FFM, no JNI/JNA.
 * All COM calls, COM releases and MFShutdown run on the calling thread.  Only the
 * selected RGB32 frame is copied to Java memory; no frame is retained natively.
 *
 * This class intentionally has no dependency on KAI-Vision or KAI's orchestration.
 */
public final class KAIWindowsMediaFoundationDecoder {
    public static final String BACKEND = "WINDOWS_MEDIA_FOUNDATION_FFM_RGB32_PTS";
    private static final int VIDEO = 0xFFFFFFFC;
    private static final int ALL_STREAMS = 0xFFFFFFFE;
    private static final int MEDIA_SOURCE = 0xFFFFFFFF;
    // MF_SOURCE_READER_FLAG (mfreadwrite.h). ERROR=0x1, ENDOFSTREAM=0x2.
    private static final int READ_ERROR = 0x00000001;
    private static final int END_OF_STREAM = 0x00000002;
    private static final int NATIVE_MEDIATYPE_CHANGED = 0x00000010;
    private static final int CURRENT_MEDIATYPE_CHANGED = 0x00000020;
    private static final int MEDIATYPE_CHANGED = NATIVE_MEDIATYPE_CHANGED | CURRENT_MEDIATYPE_CHANGED;
    private static final int STREAM_TICK = 0x00000100;
    private static final int MAX_CONSECUTIVE_FORMAT_CHANGES = 16;
    private static final int MF_VERSION = 0x00020070;
    private static final int VT_I8 = 20;
    private static final long MAX_FRAME_BYTES = 256L * 1024 * 1024;

    // Microsoft SDK mfapi.h / mfreadwrite.h GUIDs.
    private static final String MF_MT_MAJOR_TYPE = "48eba18e-f8c9-4687-bf11-0a74c9f96a8f";
    private static final String MF_MT_SUBTYPE = "f7e34c9a-42e8-4714-b74b-cb29d72c35e5";
    private static final String MF_MT_FRAME_SIZE = "1652c33d-d6b2-4012-b834-72030849a37d";
    private static final String MF_MT_FRAME_RATE = "c459a2e8-3d2c-4e44-b132-fee5156c7bb0";
    private static final String MF_MT_DEFAULT_STRIDE = "644b4e48-1e02-4516-b0eb-c01ca9d49ac6";
    private static final String MF_PD_DURATION = "6c990d33-bb8e-477a-8598-0d5d96fcd88a";
    private static final String MF_VIDEO = "73646976-0000-0010-8000-00aa00389b71";
    private static final String RGB32 = "00000016-0000-0010-8000-00aa00389b71";
    private static final String VIDEO_PROCESSING = "fb394f3d-ccf1-42ee-bbb3-f9b845d5681d";

    private KAIWindowsMediaFoundationDecoder() { }

    // Keep flags separated: the original implementation accidentally interpreted ERROR as EOS.
    static boolean readError(int flags) { return (flags & READ_ERROR) != 0; }
    static boolean endOfStream(int flags) { return (flags & END_OF_STREAM) != 0; }
    static boolean mediaTypeChanged(int flags) { return (flags & MEDIATYPE_CHANGED) != 0; }

    public record VideoInfo(Path source, int width, int height, long durationUs,
                            double averageFps, long reportedFrames, String format, String backend) { }
    public record Frame(long sequence, long pts, long timestampUs, BufferedImage image) { }
    public record DecodeStats(VideoInfo info, int emittedFrames, long firstTimestampUs,
                              long lastTimestampUs, boolean consumerStopped, double elapsedMs) { }
    @FunctionalInterface public interface FrameConsumer {
        boolean onFrame(Frame frame) throws Exception;
    }

    /** Platform gate only; actual MF/codec availability is checked upon opening the video. */
    public static boolean supported() {
        return System.getProperty("os.name", "").toLowerCase(Locale.ROOT).contains("windows")
                && "amd64".equalsIgnoreCase(System.getProperty("os.arch", ""))
                && Boolean.parseBoolean(System.getProperty("kai.video.mediaFoundation.enabled", "true"));
    }

    public static VideoInfo probe(Path source) throws Exception {
        Path input = input(source);
        requireWindows();
        try (Session s = new Session(input)) { return s.info; }
    }

    public static DecodeStats decode(Path source, long minimumIntervalUs, int maxFrames,
                                     long startTimestampUs, long endTimestampUs,
                                     FrameConsumer consumer) throws Exception {
        if (consumer == null) throw new IllegalArgumentException("consumer required");
        if (minimumIntervalUs < 1_000L || maxFrames < 0 || startTimestampUs < 0L
                || (endTimestampUs >= 0 && endTimestampUs <= startTimestampUs)) {
            throw new IllegalArgumentException("invalid video sampling request");
        }
        Path input = input(source);
        requireWindows();
        long started = System.nanoTime();
        try (Session s = new Session(input)) {
            long nextDue = startTimestampUs;
            int count = 0;
            long first = -1, last = -1;
            boolean stopped = false;
            int consecutiveTypeChanges = 0;
            if (startTimestampUs > 0) s.seek(startTimestampUs);
            while (maxFrames == 0 || count < maxFrames) {
                try (Arena scratch = Arena.ofConfined()) {
                    MemorySegment actual = scratch.allocate(ValueLayout.JAVA_INT);
                    MemorySegment flags = scratch.allocate(ValueLayout.JAVA_INT);
                    MemorySegment timestamp = scratch.allocate(ValueLayout.JAVA_LONG);
                    MemorySegment sampleOut = scratch.allocate(ValueLayout.ADDRESS);
                    check("IMFSourceReader.ReadSample", s.nativeApi.com(s.reader, 9,
                            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS,
                                    ValueLayout.JAVA_INT, ValueLayout.JAVA_INT, ValueLayout.ADDRESS,
                                    ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.ADDRESS),
                            VIDEO, 0, actual, flags, timestamp, sampleOut));
                    MemorySegment sample = sampleOut.get(ValueLayout.ADDRESS, 0);
                    try {
                        int status = flags.get(ValueLayout.JAVA_INT, 0);
                        if (readError(status))
                            throw new IOException("Media Foundation ReadSample signalled MF_SOURCE_READERF_ERROR flags=0x"
                                    + Integer.toHexString(status));
                        if (endOfStream(status)) break;
                        if (mediaTypeChanged(status)) {
                            // A seek or decoder can renegotiate its output type. Refresh
                            // the RGB32 layout instead of aborting a valid video.
                            s.refreshVideoOutputType(status);
                            if (++consecutiveTypeChanges > MAX_CONSECUTIVE_FORMAT_CHANGES)
                                throw new IOException("Media Foundation output type changed repeatedly; flags=0x"
                                        + Integer.toHexString(status));
                            // Discard the sample delivered with the change notification:
                            // its layout cannot safely be presumed to match the new type.
                            continue;
                        }
                        consecutiveTypeChanges = 0;
                        if ((status & STREAM_TICK) != 0 || sample.address() == 0) continue;
                        long pts100ns = timestamp.get(ValueLayout.JAVA_LONG, 0);
                        long ptsUs = Math.max(0, pts100ns / 10L);
                        if (ptsUs < nextDue) continue;
                        if (endTimestampUs >= 0L && ptsUs >= endTimestampUs) break;
                        BufferedImage image = s.toImage(sample);
                        if (first < 0) first = ptsUs;
                        last = ptsUs;
                        boolean next = consumer.onFrame(new Frame(count, pts100ns, ptsUs, image));
                        count++;
                        if (!next) { stopped = true; break; }
                        nextDue = ptsUs > Long.MAX_VALUE - minimumIntervalUs
                                ? Long.MAX_VALUE : ptsUs + minimumIntervalUs;
                        if (endTimestampUs >= 0 && nextDue >= endTimestampUs) break;
                        // Video files can seek near a key frame. ReadSample still checks
                        // actual presentation timestamps against nextDue after the seek.
                        if (minimumIntervalUs >= 1_000_000L &&
                                (s.info.durationUs() == 0 || nextDue < s.info.durationUs())) {
                            s.seek(nextDue);
                        }
                    } finally {
                        s.nativeApi.release(sample);
                    }
                }
            }
            return new DecodeStats(s.info, count, first, last, stopped,
                    (System.nanoTime() - started) / 1_000_000.0d);
        }
    }

    private static Path input(Path source) {
        if (source == null) throw new IllegalArgumentException("video path required");
        Path p = source.toAbsolutePath().normalize();
        if (!Files.isRegularFile(p)) throw new IllegalArgumentException("video not found: " + p);
        return p;
    }

    private static void requireWindows() {
        if (!supported()) throw new UnsupportedOperationException(
                "Windows Media Foundation requires Windows x64 and enabled Panama FFM");
    }

    /** Convert packed BGRA/XRGB bytes with the stride orientation declared by MF_MT_DEFAULT_STRIDE. */
    static BufferedImage rgb32(MemorySegment bytes, int width, int height, int stride) throws IOException {
        long expected = (long) width * height * 4;
        if (width <= 0 || height <= 0 || expected > MAX_FRAME_BYTES || stride == 0
                || Math.abs((long) stride) < (long) width * 4) {
            throw new IOException("invalid RGB32 frame geometry " + width + "x" + height + " stride=" + stride);
        }
        long required = Math.abs((long)stride) * (height - 1L) + 4L * width;
        if (required > bytes.byteSize())
            throw new IOException("RGB32 buffer too short: " + bytes.byteSize() + " expected=" + required);
        BufferedImage result = new BufferedImage(width, height, BufferedImage.TYPE_INT_RGB);
        int[] pixels = ((DataBufferInt) result.getRaster().getDataBuffer()).getData();
        for (int y = 0; y < height; y++) {
            long off = (long) (stride > 0 ? y : (height - 1 - y)) * Math.abs((long)stride);
            for (int x = 0; x < width; x++) {
                // Windows x64 little-endian: RGB32 = 0xXXRRGGBB.
                pixels[y * width + x] = bytes.get(ValueLayout.JAVA_INT_UNALIGNED, off + 4L * x) & 0x00FFFFFF;
            }
        }
        return result;
    }

    /** Windows GUID layout: Data1/2/3 little-endian, final eight bytes in wire order. */
    static MemorySegment guid(Arena arena, String string) {
        UUID uuid = UUID.fromString(string);
        MemorySegment out = arena.allocate(16L, 4L);
        long most = uuid.getMostSignificantBits();
        long least = uuid.getLeastSignificantBits();
        out.set(ValueLayout.JAVA_INT_UNALIGNED, 0L, (int)(most >>> 32));
        out.set(ValueLayout.JAVA_SHORT_UNALIGNED, 4L, (short)(most >>> 16));
        out.set(ValueLayout.JAVA_SHORT_UNALIGNED, 6L, (short)most);
        for (int i = 0; i < 8; i++)
            out.set(ValueLayout.JAVA_BYTE, 8L + i, (byte)(least >>> (56 - i * 8)));
        return out;
    }

    private static void check(String op, int hr) throws IOException {
        if (hr < 0) throw new IOException(op + " HRESULT=0x" + Integer.toHexString(hr));
    }

    /** One COM/MF apartment session per video operation (never cross threads). */
    private static final class Session implements AutoCloseable {
        private final Arena arena = Arena.ofConfined();
        private NativeApi nativeApi;
        private MemorySegment reader = MemorySegment.NULL;
        private boolean comInitialized;
        private boolean mfStarted;
        private VideoInfo info;
        private int stride;

        Session(Path input) throws Exception {
            try {
                nativeApi = new NativeApi(arena);
                check("CoInitializeEx", nativeApi.invoke(nativeApi.coInit,
                        MemorySegment.NULL, 0)); // COINIT_MULTITHREADED
                comInitialized = true; // S_FALSE still requires CoUninitialize.
                check("MFStartup", nativeApi.invoke(nativeApi.mfStartup, MF_VERSION, 0));
                mfStarted = true;
                MemorySegment attrs = MemorySegment.NULL;
                MemorySegment type = MemorySegment.NULL;
                MemorySegment current = MemorySegment.NULL;
                try {
                    MemorySegment aOut = arena.allocate(ValueLayout.ADDRESS);
                    check("MFCreateAttributes", nativeApi.invoke(nativeApi.createAttributes, aOut, 1));
                    attrs = aOut.get(ValueLayout.ADDRESS, 0);
                    check("IMFAttributes.SetUINT32", nativeApi.com(attrs, 21,
                            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS,
                                    ValueLayout.ADDRESS, ValueLayout.JAVA_INT),
                            guid(arena, VIDEO_PROCESSING), 1));
                    MemorySegment rOut = arena.allocate(ValueLayout.ADDRESS);
                    MemorySegment url = utf16(arena, input.toString());
                    check("MFCreateSourceReaderFromURL", nativeApi.invoke(nativeApi.createReader,
                            url, attrs, rOut));
                    reader = rOut.get(ValueLayout.ADDRESS, 0);
                    MemorySegment tOut = arena.allocate(ValueLayout.ADDRESS);
                    check("MFCreateMediaType", nativeApi.invoke(nativeApi.createMediaType, tOut));
                    type = tOut.get(ValueLayout.ADDRESS, 0);
                    for (String[] entry : new String[][] {{MF_MT_MAJOR_TYPE, MF_VIDEO}, {MF_MT_SUBTYPE, RGB32}}) {
                        check("IMFMediaType.SetGUID", nativeApi.com(type, 24,
                                FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS,
                                        ValueLayout.ADDRESS, ValueLayout.ADDRESS),
                                guid(arena, entry[0]), guid(arena, entry[1])));
                    }
                    check("IMFSourceReader.SetCurrentMediaType", nativeApi.com(reader, 7,
                            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS,
                                    ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS),
                            VIDEO, MemorySegment.NULL, type));
                    check("IMFSourceReader.SetStreamSelection", nativeApi.com(reader, 4,
                            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS,
                                    ValueLayout.JAVA_INT, ValueLayout.JAVA_INT), VIDEO, 1));
                    MemorySegment cOut = arena.allocate(ValueLayout.ADDRESS);
                    check("IMFSourceReader.GetCurrentMediaType", nativeApi.com(reader, 6,
                            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS,
                                    ValueLayout.JAVA_INT, ValueLayout.ADDRESS), VIDEO, cOut));
                    current = cOut.get(ValueLayout.ADDRESS, 0);
                    long size = getUint64(current, MF_MT_FRAME_SIZE);
                    int width = (int)(size >>> 32);
                    int height = (int)size;
                    if (width <= 0 || height <= 0 || (long)width * height * 4 > MAX_FRAME_BYTES)
                        throw new IOException("Unsupported Media Foundation video dimensions: " + width + "x" + height);
                    long frameRate = optionalUint64(current, MF_MT_FRAME_RATE, 0);
                    long den = frameRate & 0xFFFFFFFFL;
                    double fps = den == 0 ? 0d : (double)(frameRate >>> 32) / den;
                    MemorySegment strideOut = arena.allocate(ValueLayout.JAVA_INT);
                    int strideHr = nativeApi.com(current, 7, FunctionDescriptor.of(ValueLayout.JAVA_INT,
                                    ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.ADDRESS),
                            guid(arena, MF_MT_DEFAULT_STRIDE), strideOut);
                    // Windows Media Foundation SDK sample uses a positive default if unset.
                    stride = strideHr < 0 ? width * 4 : strideOut.get(ValueLayout.JAVA_INT, 0);
                    long durationUs = duration();
                    long frames = durationUs > 0 && fps > 0 ? Math.round(durationUs / 1_000_000d * fps) : -1L;
                    info = new VideoInfo(input, width, height, durationUs, fps, frames,
                            "MEDIA_FOUNDATION_RGB32", BACKEND);
                    System.out.println("[KAI-MF-VIDEO] stage=READY video=" + input.getFileName()
                            + " width=" + width + " height=" + height + " fps=" + fps
                            + " durationUs=" + durationUs + " stride=" + stride);
                } finally {
                    nativeApi.release(current);
                    nativeApi.release(type);
                    nativeApi.release(attrs);
                }
            } catch (Exception | Error e) {
                close();
                throw e;
            }
        }

        /** Revalidate the negotiated output after the Source Reader reports a media type change.
         * This is a normal event (including after seeking) rather than a fatal decode error.
         * Re-request RGB32 if the decoder renegotiated to another subtype.
         */
        void refreshVideoOutputType(int flags) throws Exception {
            MemorySegment current = MemorySegment.NULL;
            try {
                current = currentVideoType();
                if (!isRgb32(current)) {
                    nativeApi.release(current);
                    current = MemorySegment.NULL;
                    requestRgb32Output();
                    current = currentVideoType();
                    if (!isRgb32(current))
                        throw new IOException("Media Foundation did not restore RGB32 output after a type change");
                }
                long size = getUint64(current, MF_MT_FRAME_SIZE);
                int width = (int) (size >>> 32);
                int height = (int) size;
                if (width <= 0 || height <= 0 || (long) width * height * 4L > MAX_FRAME_BYTES)
                    throw new IOException("Invalid Media Foundation output geometry after type change: "
                            + width + "x" + height);
                MemorySegment strideOut = arena.allocate(ValueLayout.JAVA_INT);
                int strideHr = nativeApi.com(current, 7, FunctionDescriptor.of(ValueLayout.JAVA_INT,
                        ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.ADDRESS),
                        guid(arena, MF_MT_DEFAULT_STRIDE), strideOut);
                int newStride = strideHr < 0 ? width * 4 : strideOut.get(ValueLayout.JAVA_INT, 0);
                if (newStride == 0 || Math.abs((long) newStride) < (long) width * 4)
                    throw new IOException("Invalid Media Foundation stride after type change: " + newStride);
                long fr = optionalUint64(current, MF_MT_FRAME_RATE, 0L);
                long den = fr & 0xFFFFFFFFL;
                double fps = den == 0 ? info.averageFps() : (double) (fr >>> 32) / den;
                if (Double.isNaN(fps) || Double.isInfinite(fps) || fps <= 0) fps = info.averageFps();
                stride = newStride;
                long frames = info.durationUs() > 0 && fps > 0
                        ? Math.round(info.durationUs() / 1_000_000d * fps) : -1L;
                info = new VideoInfo(info.source(), width, height, info.durationUs(), fps, frames,
                        info.format(), info.backend());
                System.out.println("[KAI-MF-VIDEO] stage=OUTPUT_TYPE_REFRESH flags=0x"
                        + Integer.toHexString(flags) + " width=" + width + " height=" + height
                        + " stride=" + stride + " rgb32=true");
            } finally {
                nativeApi.release(current);
            }
        }

        private MemorySegment currentVideoType() throws Exception {
            MemorySegment result = arena.allocate(ValueLayout.ADDRESS);
            check("IMFSourceReader.GetCurrentMediaType", nativeApi.com(reader, 6,
                    FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS,
                            ValueLayout.JAVA_INT, ValueLayout.ADDRESS), VIDEO, result));
            return result.get(ValueLayout.ADDRESS, 0L);
        }

        private boolean isRgb32(MemorySegment mediaType) throws Exception {
            MemorySegment subtype = arena.allocate(16L, 4L);
            int hr = nativeApi.com(mediaType, 10,
                    FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS,
                            ValueLayout.ADDRESS, ValueLayout.ADDRESS),
                    guid(arena, MF_MT_SUBTYPE), subtype);
            if (hr < 0) return false; // Missing or unreadable subtype: request RGB32 again.
            return java.util.Arrays.equals(subtype.toArray(ValueLayout.JAVA_BYTE),
                    guid(arena, RGB32).toArray(ValueLayout.JAVA_BYTE));
        }

        private void requestRgb32Output() throws Exception {
            MemorySegment type = MemorySegment.NULL;
            try {
                MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
                check("MFCreateMediaType", nativeApi.invoke(nativeApi.createMediaType, out));
                type = out.get(ValueLayout.ADDRESS, 0L);
                for (String[] entry : new String[][] {{MF_MT_MAJOR_TYPE, MF_VIDEO}, {MF_MT_SUBTYPE, RGB32}}) {
                    check("IMFMediaType.SetGUID", nativeApi.com(type, 24,
                            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS,
                                    ValueLayout.ADDRESS, ValueLayout.ADDRESS),
                            guid(arena, entry[0]), guid(arena, entry[1])));
                }
                check("IMFSourceReader.SetCurrentMediaType(RGB32)", nativeApi.com(reader, 7,
                        FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS,
                                ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS),
                        VIDEO, MemorySegment.NULL, type));
            } finally {
                nativeApi.release(type);
            }
        }

        private long getUint64(MemorySegment object, String key) throws Exception {
            MemorySegment result = arena.allocate(ValueLayout.JAVA_LONG);
            check("IMFAttributes.GetUINT64", nativeApi.com(object, 8,
                    FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS,
                            ValueLayout.ADDRESS, ValueLayout.ADDRESS), guid(arena, key), result));
            return result.get(ValueLayout.JAVA_LONG, 0);
        }

        private long optionalUint64(MemorySegment object, String key, long fallback) {
            try { return getUint64(object, key); }
            catch (Exception e) { return fallback; }
        }

        private long duration() {
            MemorySegment value = arena.allocate(24L, 8L); // Windows x64 PROPVARIANT
            int hr;
            try {
                hr = nativeApi.com(reader, 12, FunctionDescriptor.of(ValueLayout.JAVA_INT,
                        ValueLayout.ADDRESS, ValueLayout.JAVA_INT, ValueLayout.ADDRESS,
                        ValueLayout.ADDRESS), MEDIA_SOURCE, guid(arena, MF_PD_DURATION), value);
                if (hr < 0) return 0;
                int vt = Short.toUnsignedInt(value.get(ValueLayout.JAVA_SHORT, 0));
                return (vt == VT_I8 || vt == 21)
                        ? Math.max(0, value.get(ValueLayout.JAVA_LONG, 8) / 10L) : 0L;
            } catch (Throwable e) { return 0; }
            finally {
                try { nativeApi.invoke(nativeApi.propVariantClear, value); } catch (Throwable ignored) { }
            }
        }

        void seek(long microseconds) throws Exception {
            MemorySegment prop = arena.allocate(24L, 8L);
            prop.set(ValueLayout.JAVA_SHORT, 0L, (short) VT_I8);
            prop.set(ValueLayout.JAVA_LONG, 8L, Math.multiplyExact(microseconds, 10L));
            check("IMFSourceReader.SetCurrentPosition", nativeApi.com(reader, 8,
                    FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS,
                            ValueLayout.ADDRESS, ValueLayout.ADDRESS),
                    arena.allocate(16L, 4L), prop)); // GUID_NULL, file time in 100 ns
        }

        BufferedImage toImage(MemorySegment sample) throws Exception {
            MemorySegment bufferOut = arena.allocate(ValueLayout.ADDRESS);
            check("IMFSample.ConvertToContiguousBuffer", nativeApi.com(sample, 41,
                    FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS,
                            ValueLayout.ADDRESS), bufferOut));
            MemorySegment buffer = bufferOut.get(ValueLayout.ADDRESS, 0);
            try {
                MemorySegment dataOut = arena.allocate(ValueLayout.ADDRESS);
                MemorySegment maxLength = arena.allocate(ValueLayout.JAVA_INT);
                MemorySegment actualLength = arena.allocate(ValueLayout.JAVA_INT);
                check("IMFMediaBuffer.Lock", nativeApi.com(buffer, 3,
                        FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS,
                                ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.ADDRESS),
                        dataOut, maxLength, actualLength));
                try {
                    int len = actualLength.get(ValueLayout.JAVA_INT, 0);
                    long min = Math.abs((long)stride) * (info.height() - 1L) + 4L * info.width();
                    if (len < min || len > MAX_FRAME_BYTES)
                        throw new IOException("Invalid MF RGB32 buffer length " + len + " needed=" + min);
                    MemorySegment bytes = dataOut.get(ValueLayout.ADDRESS, 0).reinterpret(len);
                    return rgb32(bytes, info.width(), info.height(), stride);
                } finally {
                    check("IMFMediaBuffer.Unlock", nativeApi.com(buffer, 4,
                            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS)));
                }
            } finally { nativeApi.release(buffer); }
        }

        @Override public void close() {
            try { if (nativeApi != null) nativeApi.release(reader); } catch (Throwable ignored) { }
            reader = MemorySegment.NULL;
            try { if (mfStarted) nativeApi.invoke(nativeApi.mfShutdown); } catch (Throwable ignored) { }
            mfStarted = false;
            try { if (comInitialized) nativeApi.invokeVoid(nativeApi.coUninit); } catch (Throwable ignored) { }
            comInitialized = false;
            arena.close();
        }
    }

    static MemorySegment utf16(Arena arena, String value) {
        MemorySegment p = arena.allocate(((long)value.length() + 1L) * 2L, 2L);
        for (int i = 0; i < value.length(); i++) p.set(ValueLayout.JAVA_CHAR, i * 2L, value.charAt(i));
        return p;
    }

    static final class NativeApi {
        final Linker linker = Linker.nativeLinker();
        final MethodHandle coInit, coUninit, mfStartup, mfShutdown;
        final MethodHandle createAttributes, createReader, createMediaType, propVariantClear;
        NativeApi(Arena arena) {
            SymbolLookup ole = SymbolLookup.libraryLookup("ole32.dll", arena);
            SymbolLookup platform = SymbolLookup.libraryLookup("mfplat.dll", arena);
            SymbolLookup readwrite = SymbolLookup.libraryLookup("mfreadwrite.dll", arena);
            coInit = fn(ole, "CoInitializeEx", ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS, ValueLayout.JAVA_INT);
            coUninit = fn(ole, "CoUninitialize", null);
            propVariantClear = fn(ole, "PropVariantClear", ValueLayout.JAVA_INT, ValueLayout.ADDRESS);
            mfStartup = fn(platform, "MFStartup", ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT, ValueLayout.JAVA_INT);
            mfShutdown = fn(platform, "MFShutdown", ValueLayout.JAVA_INT);
            createAttributes = fn(platform, "MFCreateAttributes", ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS, ValueLayout.JAVA_INT);
            createMediaType = fn(platform, "MFCreateMediaType", ValueLayout.JAVA_INT, ValueLayout.ADDRESS);
            createReader = fn(readwrite, "MFCreateSourceReaderFromURL", ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.ADDRESS);
        }
        private MethodHandle fn(SymbolLookup dll, String name, java.lang.foreign.MemoryLayout result,
                                java.lang.foreign.MemoryLayout... args) {
            MemorySegment symbol = dll.find(name).orElseThrow(() ->
                    new UnsatisfiedLinkError("Windows Media Foundation symbol missing: " + name));
            FunctionDescriptor desc = result == null ? FunctionDescriptor.ofVoid(args) : FunctionDescriptor.of(result, args);
            return linker.downcallHandle(symbol, desc);
        }
        int invoke(MethodHandle method, Object... args) {
            try { return (int)method.invokeWithArguments(args); }
            catch (Throwable t) { throw new IllegalStateException("Windows Media Foundation call failed", t); }
        }
        void invokeVoid(MethodHandle method) {
            try { method.invokeWithArguments(); }
            catch (Throwable t) { throw new IllegalStateException("Windows Media Foundation call failed", t); }
        }
        int com(MemorySegment object, int slot, FunctionDescriptor desc, Object... args) {
            if (object == null || object.address() == 0)
                throw new IllegalStateException("COM interface pointer is NULL at slot " + slot);
            try {
                MemorySegment vtable = object.reinterpret(ValueLayout.ADDRESS.byteSize()).get(ValueLayout.ADDRESS, 0L);
                MemorySegment pointer = vtable.reinterpret((long)(slot + 1) * ValueLayout.ADDRESS.byteSize())
                        .get(ValueLayout.ADDRESS, (long)slot * ValueLayout.ADDRESS.byteSize());
                MethodHandle handle = linker.downcallHandle(pointer, desc);
                Object[] all = new Object[args.length + 1];
                all[0] = object;
                System.arraycopy(args, 0, all, 1, args.length);
                return (int)handle.invokeWithArguments(all);
            } catch (Throwable t) { throw new IllegalStateException("COM method call failed at slot " + slot, t); }
        }
        void release(MemorySegment object) {
            if (object != null && object.address() != 0) {
                com(object, 2, FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS));
            }
        }
    }
}
