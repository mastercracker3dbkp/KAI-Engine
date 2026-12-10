package cl.mc3d.kai.video;

import java.nio.file.Path;

/**
 * Execute on Windows x64 with Java 25 and --enable-native-access=ALL-UNNAMED:
 * java cl.mc3d.kai.video.KAIWindowsMediaFoundationSmokeTest C:\\videos\\example.mp4
 */
public final class KAIWindowsMediaFoundationSmokeTest {
    public static void main(String[] args) throws Exception {
        if (args.length != 1) throw new IllegalArgumentException("Supply a video file path");
        Path path = Path.of(args[0]);
        var info = KAIWindowsMediaFoundationDecoder.probe(path);
        if (info.width() <= 0 || info.height() <= 0)
            throw new AssertionError("Invalid Media Foundation video dimensions");
        System.out.println("[KAI-MF-SMOKE] video=" + path + " dimensions="
                + info.width() + "x" + info.height() + " fps=" + info.averageFps()
                + " durationUs=" + info.durationUs());
        final long[] previous = {-1L};
        var stats = KAIWindowsMediaFoundationDecoder.decode(path, 1_000_000L, 4, 0L, -1L,
                f -> {
                    if (f.timestampUs() < previous[0])
                        throw new AssertionError("Video timestamps are not monotonic");
                    previous[0] = f.timestampUs();
                    if (f.image().getWidth() != info.width() || f.image().getHeight() != info.height())
                        throw new AssertionError("Frame dimensions differ from video metadata");
                    System.out.println("[KAI-MF-SMOKE] frame=" + f.sequence()
                            + " timestampUs=" + f.timestampUs());
                    return true;
                });
        if (stats.emittedFrames() == 0) throw new AssertionError("No frames decoded");
        System.out.println("[KAI-MF-SMOKE] RESULT=PASS frames=" + stats.emittedFrames()
                + " decodeMs=" + stats.elapsedMs());
    }
}
