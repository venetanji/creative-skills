import importlib.util
import json
from pathlib import Path
import subprocess
import wave
import pytest

spec=importlib.util.spec_from_file_location('assemble',Path(__file__).parents[1]/'lib'/'assemble.py')
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)


def test_exact_frames_and_master_audio(tmp_path):
    src=tmp_path/'input.mp4'
    subprocess.run(['ffmpeg','-v','error','-f','lavfi','-i','testsrc2=size=64x64:rate=24',
                    '-frames:v','49','-c:v','libx264',str(src)],check=True)
    audio=tmp_path/'master.wav'
    with wave.open(str(audio),'wb') as w:
        w.setparams((1,2,48000,146000,'NONE','not compressed'));w.writeframes(b'\0'*292000)
    out=tmp_path/'out.mp4'
    result=module.assemble_frame_spans([(src,0,49),(src,25,49)],audio,out,fps=24,width=64,height=64)
    assert result['frames']==73
    assert result['audio_samples']==146000
    with pytest.raises(ValueError,match='span'):
        module.assemble_frame_spans([(src,25,50)],None,out,fps=24,width=64,height=64)


@pytest.mark.parametrize('sequential', [False, True])
def test_reject_short_audio_and_invalid_span(tmp_path, sequential):
    src=tmp_path/'input.mp4'
    subprocess.run(['ffmpeg','-v','error','-f','lavfi','-i','color=size=64x64:rate=24',
                    '-frames:v','9','-c:v','libx264',str(src)],check=True)
    audio=tmp_path/'short.wav'
    with wave.open(str(audio),'wb') as w:
        w.setparams((1,2,48000,2,'NONE','not compressed'));w.writeframes(b'\0'*4)
    out = tmp_path / 'out.mp4'
    previous = b'previous accepted output'
    out.write_bytes(previous)
    with pytest.raises(ValueError, match='master audio too short'):
        module.assemble_frame_spans([(src, 0, 9)], audio, out, fps=24, width=64, height=64,
                                    sequential=sequential)
    assert out.read_bytes() == previous
    with pytest.raises(ValueError, match='invalid frame span'):
        module.assemble_frame_spans([(src, 3, 10)], None, out, fps=24, width=64, height=64,
                                    sequential=sequential)
    assert out.read_bytes() == previous
    assert not list(tmp_path.glob('frame-assembly-*'))


@pytest.mark.parametrize('default_second',[False,True])
def test_multitrack_coverage_selects_muxed_first_stream(tmp_path,default_second):
    src=tmp_path/'input.mp4'
    subprocess.run(['ffmpeg','-v','error','-f','lavfi','-i','color=size=64x64:rate=24',
                    '-frames:v','49','-c:v','libx264',str(src)],check=True)
    audio=tmp_path/'master.mka'
    subprocess.run(['ffmpeg','-v','error','-f','lavfi','-i','anullsrc=r=48000:cl=mono:d=0.1',
        '-f','lavfi','-i','anullsrc=r=48000:cl=stereo:d=3','-map','0:a:0','-map','1:a:0',
        '-c:a','pcm_s16le','-disposition:a:0','0','-disposition:a:1','default' if default_second else '0',str(audio)],check=True)
    out=tmp_path/'out.mp4';out.write_bytes(b'previous accepted output')
    with pytest.raises(ValueError,match='master audio too short'):
        module.assemble_frame_spans([(src,0,49)],audio,out,fps=24,width=64,height=64)
    assert out.read_bytes()==b'previous accepted output'


@pytest.mark.parametrize('sequential', [False, True])
def test_candidate_32_sample_discrepancy_preserves_destination(tmp_path,monkeypatch,sequential):
    src=tmp_path/'input.mp4'
    subprocess.run(['ffmpeg','-v','error','-f','lavfi','-i','color=size=64x64:rate=24',
                    '-frames:v','49','-c:v','libx264',str(src)],check=True)
    audio=tmp_path/'master.wav'
    with wave.open(str(audio),'wb') as w:
        w.setparams((1,2,48000,98000,'NONE','not compressed'));w.writeframes(b'\0'*196000)
    out=tmp_path/'out.mp4';out.write_bytes(b'previous accepted output')
    real_run=subprocess.run
    def run(args,**kw):
        result=real_run(args,**kw)
        if 's16le' in args and 'result.mp4' in str(args):
            result.stdout=result.stdout[:-64]
        return result
    monkeypatch.setattr(module.subprocess,'run',run)
    with pytest.raises(ValueError,match='decoded.*audio.*97968.*98000'):
        module.assemble_frame_spans([(src,0,49)],audio,out,fps=24,width=64,height=64,
                                    sequential=sequential)
    assert out.read_bytes()==b'previous accepted output'
    assert not list(tmp_path.glob('frame-assembly-*'))


def test_sequential_retains_marked_frames_and_exact_duration(tmp_path):
    sources = [tmp_path / 'first source.mp4', tmp_path / "second's source.mp4"]
    for src, base in zip(sources, (25, 130)):
        raw = b''.join(bytes([base + 8 * frame]) * 4096 + bytes([128]) * 2048 for frame in range(10))
        subprocess.run(['ffmpeg', '-v', 'error', '-f', 'rawvideo', '-pix_fmt', 'yuv420p',
                        '-s', '64x64', '-r', '24', '-i', '-', '-c:v', 'libx264', '-crf', '0',
                        '-threads', '1', str(src)], input=raw, check=True)
    audio = tmp_path / 'master.wav'
    with wave.open(str(audio), 'wb') as master:
        master.setparams((1, 2, 48000, 24000, 'NONE', 'not compressed'))
        master.writeframes(b'\0' * 48000)

    first, second = sources
    spans = [(first, 2, 5), (second, 1, 3), (first, 8, 9), (second, 6, 8)]
    out = tmp_path / 'out.mp4'
    result = module.assemble_frame_spans(spans, audio, out, fps=24, width=64, height=64,
                                         sequential=True, threads=2)
    assert result == dict(frames=8, fps=24, width=64, height=64, audio_samples=16000)
    raw = subprocess.check_output(['ffmpeg', '-v', 'error', '-threads', '1', '-i', str(out),
                                   '-map', '0:v:0', '-pix_fmt', 'yuv420p', '-f', 'rawvideo',
                                   '-threads', '1', '-'])
    assert len(raw) == 8 * 6144
    assert list(raw[2080::6144]) == pytest.approx([41, 49, 57, 138, 146, 89, 178, 186], abs=2)

    probe = json.loads(subprocess.check_output(['ffprobe', '-v', 'error', '-show_streams',
                                               '-show_entries', 'stream=codec_type,time_base,start_pts,duration_ts',
                                               '-of', 'json', str(out)]))
    video_stream, audio_stream = probe['streams']
    assert (video_stream['codec_type'], video_stream['time_base']) == ('video', '1/24000')
    assert (video_stream['start_pts'], video_stream['duration_ts']) == (0, 8000)
    assert (audio_stream['codec_type'], audio_stream['time_base']) == ('audio', '1/48000')
    assert (audio_stream['start_pts'], audio_stream['duration_ts']) == (0, 16000)
    pcm = subprocess.check_output(['ffmpeg', '-v', 'error', '-i', str(out), '-map', '0:a:0',
                                   '-f', 's16le', '-'])
    assert len(pcm) == 16000 * 2
    assert not list(tmp_path.glob('frame-assembly-*'))


def test_sequential_bounds_commands_for_107_spans(tmp_path, monkeypatch):
    src = tmp_path / 'input.mp4'
    subprocess.run(['ffmpeg', '-v', 'error', '-f', 'lavfi', '-i', 'color=size=64x64:rate=24',
                    '-frames:v', '3', '-c:v', 'libx264', '-threads', '1', str(src)], check=True)
    audio = tmp_path / 'master.wav'
    with wave.open(str(audio), 'wb') as master:
        master.setparams((1, 2, 48000, 218000, 'NONE', 'not compressed'))
        master.writeframes(b'\0' * 436000)

    real_run = subprocess.run
    commands = []
    encoder_log = b''

    def run(args, **kwargs):
        nonlocal encoder_log
        commands.append(args)
        if 'libx264' in args and not encoder_log:
            verbose = args.copy()
            verbose[verbose.index('-v') + 1] = 'verbose'
            result = real_run(verbose, **kwargs)
            encoder_log = result.stderr
            return result
        return real_run(args, **kwargs)

    monkeypatch.setattr(module.subprocess, 'run', run)
    result = module.assemble_frame_spans([(src, 1, 2)] * 107, audio, tmp_path / 'out.mp4',
                                         fps=24, width=64, height=64, sequential=True, threads=2)
    assert result['frames'] == 107
    assert result['audio_samples'] == 214000
    encodes = [cmd for cmd in commands if 'libx264' in cmd]
    mux, = [cmd for cmd in commands if 'concat' in cmd]
    assert len(encodes) == 107
    assert b' threads=2 lookahead_threads=1 ' in encoder_log
    for cmd in encodes:
        assert cmd.count('-i') == 1
        assert cmd[cmd.index('-i') - 2:cmd.index('-i')] == ['-threads', '2']
        assert cmd[cmd.index('-c:v') + 2:].count('-threads') == 1
        assert cmd[cmd.index('-filter_threads') + 1] == '2'
    for cmd in commands:
        assert '-shortest' not in cmd
        if cmd[0] == 'ffprobe':
            assert cmd[cmd.index('-threads') + 1] == '2'
        elif cmd != mux:
            assert cmd.count('-i') == 1
    assert mux.count('-i') == 2
    assert mux[mux.index('-c:v') + 1] == 'copy'
    assert not list(tmp_path.glob('frame-assembly-*'))
