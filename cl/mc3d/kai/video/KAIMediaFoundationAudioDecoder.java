package cl.mc3d.kai.video;

import java.io.IOException;
import java.lang.foreign.Arena;
import java.lang.foreign.FunctionDescriptor;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.nio.file.Files;
import java.nio.file.Path;

/**
 * Windows Media Foundation audio track decoding using Java 25 FFM/Panama.
 * Extracts PCM16 from the first audio stream using IMFSourceReader and streams
 * resampled 16-kHz PCM16 WAV via KAIPcm16WavWriter, without FFmpeg/JNI/JNA.
 * No callback or COM pointer crosses threads. The audio origin is the first
 * actual audio sample PTS, and is referenced to the first decoded video PTS.
 */
public final class KAIMediaFoundationAudioDecoder {
    private static final int AUDIO = 0xFFFFFFFD;
    private static final int ALL_STREAMS = 0xFFFFFFFE;
    private static final int MF_VERSION = 0x00020070;
    private static final int MF_E_INVALIDSTREAMNUMBER = 0xC00D36B3;
    private static final int READ_ERROR = 1, END_OF_STREAM = 2;
    private static final int TYPE_CHANGED = 0x10 | 0x20;
    private static final int STREAM_TICK = 0x100;
    private static final String MF_MT_MAJOR_TYPE = "48eba18e-f8c9-4687-bf11-0a74c9f96a8f";
    private static final String MF_MT_SUBTYPE = "f7e34c9a-42e8-4714-b74b-cb29d72c35e5";
    private static final String MF_MT_AUDIO_NUM_CHANNELS = "37e48bf5-645e-4c5b-89de-ada9e29b696a";
    private static final String MF_MT_AUDIO_SAMPLES_PER_SECOND = "5faeeae7-0290-4c31-9e8a-c534f68d9dba";
    private static final String MF_MT_AUDIO_BITS_PER_SAMPLE = "f2deb57f-40fa-4764-aa33-ed4f2d1ff669";
    private static final String MF_AUDIO = "73647561-0000-0010-8000-00aa00389b71";
    private static final String PCM = "00000001-0000-0010-8000-00aa00389b71";
    private static final long MAX_SAMPLE_BYTES = 64L*1024*1024;

    private KAIMediaFoundationAudioDecoder() { }
    public record AudioInfo(boolean hasAudio,int nativeChannels,int outputChannels,
                            int nativeSampleRate,long audioStartUs,long videoStartUs,
                            long wavFrames) {
        public double timelineOffsetSeconds() {
            return hasAudio ? (audioStartUs-videoStartUs)/1_000_000.0d : 0.0d;
        }
    }
    /** Queries native stream metadata. An unsupported codec is NOT equivalent to silence. */
    public static boolean hasAudio(Path source) throws Exception {
        requireSupported(source);
        try (Session session=new Session(source,false)) {return session.hasAudio;}
    }

    /** Fully decodes a video audio track to a 16-kHz PCM16 WAV; no output if no audio stream. */
    public static AudioInfo decode(Path video,Path outputWav) throws Exception {
        requireSupported(video);
        try (Session session = new Session(video,true)) {
            if (!session.hasAudio)
                return new AudioInfo(false,0,0,0,0,0,0);
            long videoPtsUs = firstVideoPts(video);
            // Opening the output only after metadata/codec negotiation preserves
            // existing files when the input has no audio or a decoder cannot open.
            try (KAIPcm16WavWriter wav=new KAIPcm16WavWriter(outputWav,
                    session.sampleRate,session.channels)) {
                int formatNotifications=0;
                for (;;) {
                    try (Arena scratch=Arena.ofConfined()) {
                        MemorySegment actual=scratch.allocate(ValueLayout.JAVA_INT);
                        MemorySegment flags=scratch.allocate(ValueLayout.JAVA_INT);
                        MemorySegment timestamp=scratch.allocate(ValueLayout.JAVA_LONG);
                        MemorySegment out=scratch.allocate(ValueLayout.ADDRESS);
                        check("IMFSourceReader.ReadSample(audio)",session.api.com(session.reader,9,
                                FunctionDescriptor.of(ValueLayout.JAVA_INT,ValueLayout.ADDRESS,
                                        ValueLayout.JAVA_INT,ValueLayout.JAVA_INT,ValueLayout.ADDRESS,
                                        ValueLayout.ADDRESS,ValueLayout.ADDRESS,ValueLayout.ADDRESS),
                                AUDIO,0,actual,flags,timestamp,out));
                        MemorySegment sample=out.get(ValueLayout.ADDRESS,0);
                        try {
                            int state=flags.get(ValueLayout.JAVA_INT,0);
                            if ((state&READ_ERROR)!=0)
                                throw new IOException("Media Foundation audio ReadSample ERROR flags=0x"
                                        +Integer.toHexString(state));
                            if ((state&END_OF_STREAM)!=0) break;
                            if ((state&TYPE_CHANGED)!=0) {
                                // Formats may be renegotiated after seek or a decoder event.
                                // Refresh metadata and refuse mid-stream changes in PCM geometry.
                                session.verifyCurrentPcm();
                                if (++formatNotifications>16)
                                    throw new IOException("Media Foundation audio type repeatedly changed");
                                continue;
                            }
                            formatNotifications=0;
                            if ((state&STREAM_TICK)!=0 || sample.address()==0) continue;
                            byte[] bytes=session.readSample(sample);
                            wav.append(bytes,timestamp.get(ValueLayout.JAVA_LONG,0)/10L);
                        } finally {session.api.release(sample);}
                    }
                }
                if (wav.outputFrames()==0)
                    throw new IOException("Audio stream present, but no PCM samples decoded");
                AudioInfo info=new AudioInfo(true,session.channels,wav.outputChannels(),
                        session.sampleRate,wav.firstPtsUs(),videoPtsUs,wav.outputFrames());
                System.out.println("[KAI-MF-AUDIO] stage=READY channels="+info.nativeChannels()
                        +" wavChannels="+info.outputChannels()+" sourceHz="+info.nativeSampleRate()
                        +" wavHz="+KAIPcm16WavWriter.OUTPUT_RATE+" audioStartUs="+info.audioStartUs()
                        +" videoStartUs="+info.videoStartUs()
                        +" offsetSeconds="+info.timelineOffsetSeconds()
                        +" frames="+info.wavFrames());
                return info;
            }
        }
    }

    private static long firstVideoPts(Path input) throws Exception {
        var stats=KAIWindowsMediaFoundationDecoder.decode(input,1000L,1,0L,-1L,
                frame->false);
        if (stats.firstTimestampUs()<0)
            throw new IOException("Cannot determine first video presentation timestamp");
        return stats.firstTimestampUs();
    }
    private static void requireSupported(Path video) throws IOException {
        if (!KAIWindowsMediaFoundationDecoder.supported())
            throw new UnsupportedOperationException("Media Foundation audio requires enabled Windows x64 FFM");
        if (video==null || !Files.isRegularFile(video))
            throw new IOException("Video file not found: "+video);
    }
    private static void check(String op,int hr) throws IOException {
        if (hr<0) throw new IOException(op+" HRESULT=0x"+Integer.toHexString(hr));
    }

    private static final class Session implements AutoCloseable {
        final Arena arena=Arena.ofConfined();
        KAIWindowsMediaFoundationDecoder.NativeApi api;
        MemorySegment reader=MemorySegment.NULL;
        boolean comInitialized,mfStarted,hasAudio;
        int channels,sampleRate;
        Session(Path input,boolean configurePcm) throws Exception {
            try {
                api=new KAIWindowsMediaFoundationDecoder.NativeApi(arena);
                check("CoInitializeEx",api.invoke(api.coInit,MemorySegment.NULL,0));
                comInitialized=true;
                check("MFStartup",api.invoke(api.mfStartup,MF_VERSION,0));
                mfStarted=true;
                MemorySegment rOut=arena.allocate(ValueLayout.ADDRESS);
                check("MFCreateSourceReaderFromURL",api.invoke(api.createReader,
                        KAIWindowsMediaFoundationDecoder.utf16(arena,input.toString()),
                        MemorySegment.NULL,rOut));
                reader=rOut.get(ValueLayout.ADDRESS,0);
                // This query distinguishes a missing audio track from a codec error.
                MemorySegment tOut=arena.allocate(ValueLayout.ADDRESS);
                int hr=api.com(reader,5,FunctionDescriptor.of(ValueLayout.JAVA_INT,
                                ValueLayout.ADDRESS,ValueLayout.JAVA_INT,ValueLayout.JAVA_INT,
                                ValueLayout.ADDRESS),AUDIO,0,tOut);
                if (hr==MF_E_INVALIDSTREAMNUMBER) {hasAudio=false;return;}
                check("IMFSourceReader.GetNativeMediaType(audio)",hr);
                hasAudio=true;
                api.release(tOut.get(ValueLayout.ADDRESS,0));
                if (configurePcm) configure();
            } catch(Exception | Error e) {close();throw e;}
        }
        private void configure() throws Exception {
            MemorySegment type=MemorySegment.NULL;
            try {
                check("IMFSourceReader.SetStreamSelection(all,false)",api.com(reader,4,
                        FunctionDescriptor.of(ValueLayout.JAVA_INT,ValueLayout.ADDRESS,
                                ValueLayout.JAVA_INT,ValueLayout.JAVA_INT),ALL_STREAMS,0));
                MemorySegment typeOut=arena.allocate(ValueLayout.ADDRESS);
                check("MFCreateMediaType",api.invoke(api.createMediaType,typeOut));
                type=typeOut.get(ValueLayout.ADDRESS,0);
                setGuid(type,MF_MT_MAJOR_TYPE,MF_AUDIO);
                setGuid(type,MF_MT_SUBTYPE,PCM);
                check("IMFSourceReader.SetCurrentMediaType(audio,PCM)",api.com(reader,7,
                        FunctionDescriptor.of(ValueLayout.JAVA_INT,ValueLayout.ADDRESS,
                                ValueLayout.JAVA_INT,ValueLayout.ADDRESS,ValueLayout.ADDRESS),
                        AUDIO,MemorySegment.NULL,type));
                verifyCurrentPcm(true);
                check("IMFSourceReader.SetStreamSelection(audio,true)",api.com(reader,4,
                        FunctionDescriptor.of(ValueLayout.JAVA_INT,ValueLayout.ADDRESS,
                                ValueLayout.JAVA_INT,ValueLayout.JAVA_INT),AUDIO,1));
            } finally {if(api!=null) api.release(type);}
        }
        private void setGuid(MemorySegment type,String attribute,String value) throws Exception {
            check("IMFMediaType.SetGUID",api.com(type,24,
                    FunctionDescriptor.of(ValueLayout.JAVA_INT,ValueLayout.ADDRESS,
                            ValueLayout.ADDRESS,ValueLayout.ADDRESS),
                    KAIWindowsMediaFoundationDecoder.guid(arena,attribute),
                    KAIWindowsMediaFoundationDecoder.guid(arena,value)));
        }
        void verifyCurrentPcm() throws Exception {verifyCurrentPcm(false);}
        private void verifyCurrentPcm(boolean initial) throws Exception {
            MemorySegment type=MemorySegment.NULL;
            try {
                MemorySegment out=arena.allocate(ValueLayout.ADDRESS);
                check("IMFSourceReader.GetCurrentMediaType(audio)",api.com(reader,6,
                        FunctionDescriptor.of(ValueLayout.JAVA_INT,ValueLayout.ADDRESS,
                                ValueLayout.JAVA_INT,ValueLayout.ADDRESS),AUDIO,out));
                type=out.get(ValueLayout.ADDRESS,0);
                int bps=attribute(type,MF_MT_AUDIO_BITS_PER_SAMPLE);
                int rate=attribute(type,MF_MT_AUDIO_SAMPLES_PER_SECOND);
                int ch=attribute(type,MF_MT_AUDIO_NUM_CHANNELS);
                if (bps!=16 || rate<8000 || rate>384000 || ch<1 || ch>32)
                    throw new IOException("Unsupported MF PCM format: bits="+bps+" rate="+rate+" channels="+ch);
                if (!initial && (channels!=ch || sampleRate!=rate))
                    throw new IOException("MF audio format changed during stream: "+ch+" channels at "+rate+" Hz");
                channels=ch;sampleRate=rate;
            } finally {if(api!=null)api.release(type);}
        }
        private int attribute(MemorySegment type,String guid) throws Exception {
            MemorySegment result=arena.allocate(ValueLayout.JAVA_INT);
            check("IMFAttributes.GetUINT32",api.com(type,7,
                    FunctionDescriptor.of(ValueLayout.JAVA_INT,ValueLayout.ADDRESS,
                            ValueLayout.ADDRESS,ValueLayout.ADDRESS),
                    KAIWindowsMediaFoundationDecoder.guid(arena,guid),result));
            return result.get(ValueLayout.JAVA_INT,0);
        }
        byte[] readSample(MemorySegment sample) throws Exception {
            MemorySegment buffer=MemorySegment.NULL;
            // Important for long videos: packet-local FFM allocations must not
            // accumulate in the session-lifetime native Arena.
            try (Arena scratch=Arena.ofConfined()) {
                MemorySegment out=scratch.allocate(ValueLayout.ADDRESS);
                check("IMFSample.ConvertToContiguousBuffer",api.com(sample,41,
                        FunctionDescriptor.of(ValueLayout.JAVA_INT,ValueLayout.ADDRESS,
                                ValueLayout.ADDRESS),out));
                buffer=out.get(ValueLayout.ADDRESS,0);
                MemorySegment data=scratch.allocate(ValueLayout.ADDRESS);
                MemorySegment maximum=scratch.allocate(ValueLayout.JAVA_INT);
                MemorySegment actual=scratch.allocate(ValueLayout.JAVA_INT);
                check("IMFMediaBuffer.Lock",api.com(buffer,3,
                        FunctionDescriptor.of(ValueLayout.JAVA_INT,ValueLayout.ADDRESS,
                                ValueLayout.ADDRESS,ValueLayout.ADDRESS,ValueLayout.ADDRESS),
                        data,maximum,actual));
                try {
                    int length=actual.get(ValueLayout.JAVA_INT,0);
                    if (length<0 || length>MAX_SAMPLE_BYTES || length%(channels*2)!=0)
                        throw new IOException("Invalid native PCM buffer length: "+length);
                    if (length==0) return new byte[0];
                    return data.get(ValueLayout.ADDRESS,0).reinterpret(length).toArray(ValueLayout.JAVA_BYTE);
                } finally {
                    check("IMFMediaBuffer.Unlock",api.com(buffer,4,
                            FunctionDescriptor.of(ValueLayout.JAVA_INT,ValueLayout.ADDRESS)));
                }
            } finally {if(api!=null)api.release(buffer);}
        }
        @Override public void close() {
            try{if(api!=null)api.release(reader);}catch(Throwable ignored){}
            reader=MemorySegment.NULL;
            try{if(mfStarted)api.invoke(api.mfShutdown);}catch(Throwable ignored){}
            mfStarted=false;
            try{if(comInitialized)api.invokeVoid(api.coUninit);}catch(Throwable ignored){}
            comInitialized=false;
            arena.close();
        }
    }
}
