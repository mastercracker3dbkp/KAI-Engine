package cl.mc3d.kai.video;

import java.io.IOException;
import java.io.RandomAccessFile;
import java.nio.file.Files;
import java.nio.file.Path;

/**
 * Bounded-memory PCM16 resampling and RIFF/WAV emission for Media Foundation audio.
 * Each packet carries its source PTS in microseconds. Silence is inserted for real
 * timestamp gaps rather than compressing the video timeline. Never stores full audio.
 * No native dependency: this class can also be regression-tested on Linux.
 */
public final class KAIPcm16WavWriter implements AutoCloseable {
    public static final int OUTPUT_RATE = 16_000;
    private final RandomAccessFile file;
    private final int sourceRate, sourceChannels, outputChannels;
    private final double[] previous;
    private boolean hasPrevious;
    private long sourceFrames, outputFrames, firstPtsUs = Long.MIN_VALUE;
    private double nextOutputSourcePosition;
    private boolean closed;

    public KAIPcm16WavWriter(Path destination, int sourceRate, int sourceChannels) throws IOException {
        if (destination == null || sourceRate < 8_000 || sourceRate > 384_000
                || sourceChannels < 1 || sourceChannels > 32)
            throw new IllegalArgumentException("Unsupported PCM input rate/channels");
        this.sourceRate = sourceRate;
        this.sourceChannels = sourceChannels;
        outputChannels = Math.min(2, sourceChannels);
        previous = new double[outputChannels];
        Files.createDirectories(destination.toAbsolutePath().normalize().getParent());
        file = new RandomAccessFile(destination.toFile(), "rw");
        file.setLength(0);
        writeHeader();
    }

    public int outputChannels() { return outputChannels; }
    public int sourceRate() { return sourceRate; }
    public long outputFrames() { return outputFrames; }
    public long firstPtsUs() { return firstPtsUs; }

    /** PCM16 interleaved little-endian, at the native Media Foundation rate. */
    public void append(byte[] pcm, long packetPtsUs) throws IOException {
        if (closed) throw new IOException("WAV already closed");
        if (pcm == null || pcm.length % (2 * sourceChannels) != 0)
            throw new IOException("Misaligned PCM16 packet");
        if (pcm.length == 0) return;
        if (firstPtsUs == Long.MIN_VALUE) firstPtsUs = packetPtsUs;
        if (packetPtsUs < firstPtsUs - 100_000L)
            throw new IOException("Audio PTS moved before initial sample");
        long target = Math.max(0, Math.round((packetPtsUs-firstPtsUs) * (sourceRate / 1_000_000d)));
        // Timing differences smaller than 80 ms are encoder rounding/jitter;
        // genuine timestamp gaps must remain aligned when Whisper is invoked.
        long discrepancy = target - sourceFrames;
        long tolerance = Math.max(1, sourceRate / 500); // allow ~2 ms PTS rounding
        if (discrepancy > tolerance) {
            if (discrepancy > (long)sourceRate * 3600 * 4)
                throw new IOException("Unreasonably long gap in audio PTS");
            double[] silence = new double[outputChannels];
            for (long i=0; i<discrepancy; i++) accept(silence);
        } else if (discrepancy < -tolerance)
            throw new IOException("Overlapping/non-monotonic audio PTS: " + discrepancy + " frames");
        for (int pos=0; pos<pcm.length; pos+=sourceChannels*2) {
            double[] frame = new double[outputChannels];
            if (sourceChannels == 1 || sourceChannels == 2) {
                for (int ch=0; ch<outputChannels; ch++) frame[ch] = sample(pcm, pos+2*ch);
            } else {
                // Generic multichannel fold-down. Retains two distinct acoustic
                // outputs, but cannot guarantee spatial fidelity without a mask.
                int[] counts = new int[2];
                for (int ch=0; ch<sourceChannels; ch++) {
                    int dest=ch%2;frame[dest]+=sample(pcm,pos+2*ch);counts[dest]++;
                }
                for (int ch=0; ch<2; ch++) frame[ch]/=Math.max(1,counts[ch]);
            }
            accept(frame);
        }
    }

    private static short sample(byte[] b,int off) {
        return (short)((b[off]&0xff)|((b[off+1]&0xff)<<8));
    }

    private void accept(double[] value) throws IOException {
        if (!hasPrevious) {
            for(int ch=0;ch<outputChannels;ch++) previous[ch]=value[ch];
            hasPrevious=true;
            sourceFrames=1;
            emit(previous);
            nextOutputSourcePosition = (double)sourceRate / OUTPUT_RATE;
            return;
        }
        long currentIndex = sourceFrames;
        while (nextOutputSourcePosition <= currentIndex + 1e-8) {
            double fraction = Math.max(0, Math.min(1, nextOutputSourcePosition-(currentIndex-1)));
            double[] interpolated = new double[outputChannels];
            for(int ch=0;ch<outputChannels;ch++)
                interpolated[ch] = previous[ch]*(1-fraction) + value[ch]*fraction;
            emit(interpolated);
            nextOutputSourcePosition += (double)sourceRate / OUTPUT_RATE;
        }
        System.arraycopy(value,0,previous,0,outputChannels);
        sourceFrames++;
    }

    private void emit(double[] samples) throws IOException {
        if (outputFrames >= (0xFFFFFFFFL-36L)/(outputChannels*2L))
            throw new IOException("WAV RIFF 4GiB limit exceeded");
        for (double sample: samples) {
            int v = (int)Math.round(Math.max(-32768,Math.min(32767,sample)));
            file.writeByte(v & 255);
            file.writeByte((v >>> 8) & 255);
        }
        outputFrames++;
    }

    private void writeHeader() throws IOException {
        ascii("RIFF"); uint32(0); ascii("WAVE"); ascii("fmt "); uint32(16);
        uint16(1); uint16(outputChannels); uint32(OUTPUT_RATE);
        uint32((long)OUTPUT_RATE*outputChannels*2L);uint16(outputChannels*2);uint16(16);
        ascii("data");uint32(0);
    }
    private void ascii(String text) throws IOException {file.writeBytes(text);}
    private void uint16(int n) throws IOException {file.writeByte(n&255);file.writeByte((n>>>8)&255);}
    private void uint32(long n) throws IOException {
        for(int i=0;i<4;i++) file.writeByte((int)(n>>>(8*i))&255);
    }
    @Override public void close() throws IOException {
        if (closed) return;
        closed=true;
        try {
            long dataBytes=outputFrames*outputChannels*2L;
            file.seek(4);uint32(dataBytes+36L);
            file.seek(40);uint32(dataBytes);
        } finally {file.close();}
    }
}
