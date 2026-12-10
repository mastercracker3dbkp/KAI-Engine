package cl.mc3d.kai.video;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import javax.sound.sampled.AudioSystem;

/** Portable deterministic PCM16/WAV tests; no Windows/FFmpeg or native runtime. */
public final class KAIPcm16WavWriterSelfTest {
    private KAIPcm16WavWriterSelfTest() { }
    public static void main(String[] args) throws Exception {
        Path dir=Files.createTempDirectory("kai-mf-audio-contract-");
        try {
            for(int rate:new int[]{16_000,44_100,48_000})
                for(int channels:new int[]{1,2,6}) testRate(dir,rate,channels);
            testGap(dir);
            testInvalid(dir);
            System.out.println("[KAI-MF-AUDIO-SELFTEST] RIFF=PASS rates=PASS monoStereoMultichannel=PASS gaps=PASS alignment=PASS");
        } finally {
            try (var files=Files.list(dir)) { for(Path p:files.toList()) Files.deleteIfExists(p); }
            Files.deleteIfExists(dir);
        }
    }
    private static void testRate(Path dir,int hz,int channels) throws Exception {
        Path wav=dir.resolve("tone-"+hz+"-"+channels+".wav");
        byte[] samples = sine(hz,channels,hz/5);
        try(var writer=new KAIPcm16WavWriter(wav,hz,channels)) {
            // Two packets with correct timestamps, one continuous clip.
            int frames=hz/10;int split=frames*channels*2;
            writer.append(java.util.Arrays.copyOfRange(samples,0,split),2_000_000);
            writer.append(java.util.Arrays.copyOfRange(samples,split,samples.length),2_100_000);
            check(writer.firstPtsUs()==2_000_000L,"first sample PTS");
            check(writer.outputChannels()==Math.min(2,channels),"output channel mapping");
        }
        try(var ais=AudioSystem.getAudioInputStream(wav.toFile())) {
            check((int)ais.getFormat().getSampleRate()==16_000,"sample rate");
            check(ais.getFormat().getSampleSizeInBits()==16,"bit depth");
            check(ais.getFormat().getChannels()==Math.min(2,channels),"channel count");
            check(Math.abs(ais.getFrameLength()-3200)<=1,"duration 200ms");
        }
    }
    private static byte[] sine(int hz,int channels,int count) {
        byte[] bytes=new byte[count*channels*2];
        for(int f=0;f<count;f++)
            for(int ch=0;ch<channels;ch++) {
                int value=(int)(20_000*Math.sin(2*Math.PI*440*f/hz+(ch%2)*.5));
                int k=(f*channels+ch)*2;
                bytes[k]=(byte)value;bytes[k+1]=(byte)(value>>>8);
            }
        return bytes;
    }
    private static void testGap(Path dir) throws Exception {
        Path wav=dir.resolve("gap.wav");
        try(var writer=new KAIPcm16WavWriter(wav,48_000,1)) {
            writer.append(sine(48_000,1,4800),0);
            writer.append(sine(48_000,1,4800),600_000);
            check(writer.outputFrames() >= 11_000 && writer.outputFrames() <= 11_300,
                    "PTS gap must be padded as silence rather than shortened");
        }
    }
    private static void testInvalid(Path dir) throws Exception {
        try(var writer=new KAIPcm16WavWriter(dir.resolve("invalid.wav"),44_100,2)) {
            try {writer.append(new byte[3],0);throw new AssertionError("misalignment accepted");}
            catch(IOException correct) { }
        }
    }
    private static void check(boolean ok,String message) { if(!ok)throw new AssertionError(message); }
}
