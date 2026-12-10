package cl.mc3d.kai.video;

import java.nio.file.Files;
import java.nio.file.Path;
import javax.sound.sampled.AudioSystem;

/**
 * Native smoke test to run on Windows 11 + Java 25 + native access enabled.
 * Usage: KAIMediaFoundationAudioSmokeTest video.mp4 [expected-offset-seconds]
 * An optional expected delay validates the A/V PTS alignment of synthetic MP4s.
 */
public final class KAIMediaFoundationAudioSmokeTest {
    private KAIMediaFoundationAudioSmokeTest() { }
    public static void main(String[] args) throws Exception {
        if(args.length<1 || args.length>2)
            throw new IllegalArgumentException("Supply video.mp4 [expected-offset-seconds]");
        Path video=Path.of(args[0]);
        Path wav=Files.createTempFile("kai-mf-audio-smoke-",".wav");
        try {
            boolean present=KAIMediaFoundationAudioDecoder.hasAudio(video);
            var audio=KAIMediaFoundationAudioDecoder.decode(video,wav);
            if(audio.hasAudio()!=present)throw new AssertionError("Audio probe and decode disagree");
            if(!present) {
                System.out.println("[KAI-MF-AUDIO-SMOKE] RESULT=PASS no audio stream");return;
            }
            try(var stream=AudioSystem.getAudioInputStream(wav.toFile())) {
                if((int)stream.getFormat().getSampleRate()!=16_000
                        ||stream.getFormat().getSampleSizeInBits()!=16
                        ||stream.getFrameLength()==0
                        ||stream.getFormat().getChannels()!=audio.outputChannels())
                    throw new AssertionError("Invalid MF WAV payload");
            }
            if(args.length==2 && Math.abs(audio.timelineOffsetSeconds()-Double.parseDouble(args[1]))>0.12)
                throw new AssertionError("A/V offset mismatch: "+audio.timelineOffsetSeconds());
            System.out.println("[KAI-MF-AUDIO-SMOKE] RESULT=PASS native PCM16 WAV PTS offset="
                    +audio.timelineOffsetSeconds()+" nativeChannels="+audio.nativeChannels());
        } finally {Files.deleteIfExists(wav);}
    }
}
