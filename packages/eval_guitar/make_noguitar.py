"""No-guitar scenes where 'other' is loud: the rock/pop guitar MIDI part re-rendered as
organ, strings and synth pad (FluidSynth, TimGM6mb), plus the original piano/drums/bass.
Used to check the guitar backup never invents a guitar from non-guitar 'other' sounds."""
import os, numpy as np, pretty_midi, soundfile as sf
TD=os.environ.get("MUSIFIND_TESTDATA","testdata"); SF=os.path.join(os.path.dirname(pretty_midi.__file__),"TimGM6mb.sf2")
for song, prog, name in [("rock_132bpm",19,"organ"),("pop_100bpm",48,"strings"),("rock_132bpm",89,"pad")]:
    pm=pretty_midi.PrettyMIDI(f"{TD}/{song}/guitar.mid"); pm.instruments[0].program=prog
    y=pm.fluidsynth(fs=44100,sf2_path=SF); y=np.stack([y,y]).astype(np.float32)
    rest=sum(sf.read(f"{TD}/{song}/{k}.wav",dtype="float32",always_2d=True)[0].T for k in ("piano","drums","bass"))
    n=rest.shape[1]; y=np.pad(y,((0,0),(0,max(0,n-y.shape[1]))))[:, :n]
    y*= np.sqrt(np.mean(rest**2))/np.sqrt(np.mean(y**2)+1e-12)*10**(-1/20)
    mix=y+rest; mix*=0.95/np.abs(mix).max()
    d=f"noguitar/{name}"; os.makedirs(d,exist_ok=True); sf.write(f"{d}/mix.wav",mix.T,44100,subtype="FLOAT")
    os.system(f"ffmpeg -v error -y -i {d}/mix.wav -b:a 320k {d}/mix.mp3"); print(d)
