"""Real-recording guitar test: GuitarSet mic recordings (CC BY 4.0) over real
MUSDB18-HQ drums+bass+vocals (the 'other' stem is left out because it can contain guitar).
Two scenes also get the synthetic piano part from testdata, to test guitar/piano bleed."""
import io, json, os, sys, numpy as np, soundfile as sf, pyarrow.parquet as pq
SR=44100; DUR=25
TD=os.environ.get("MUSIFIND_TESTDATA","testdata")
gs=pq.read_table(sys.argv[1],columns=['track_id','audio_mono_mic','notes']).to_pylist()
gs={r['track_id']:r for r in gs}
mt=pq.read_table(sys.argv[2]).to_pylist()
mus={}
for r in mt:
    song=r['path'].split('/')[2]; mus.setdefault(song,{})[r['instrument']]=r['audio']['bytes']
def rd(b):
    x,sr=sf.read(io.BytesIO(b),dtype='float32',always_2d=True); assert sr==SR; return x.T
def rms(x): return float(np.sqrt(np.mean(x**2))+1e-12)
scenes=[("real_funk_comp","00_Funk1-97-C_comp","Music Delta - 80s Rock",0,None),
        ("real_bn_solo","00_BN3-119-G_solo","ANiMAL - Easy Tiger",60,None),
        ("real_funk_solo_piano","00_Funk2-119-G_solo","Music Delta - 80s Rock",8,"pop_100bpm"),
        ("real_bn_comp_piano","00_BN2-131-B_comp","ANiMAL - Easy Tiger",90,"waltz_84bpm")]
for name,tid,song,off,pianosrc in scenes:
    d=f"real/{name}"; os.makedirs(d,exist_ok=True)
    g=rd(gs[tid]['audio_mono_mic']['bytes'])[:, :DUR*SR]; g=np.repeat(g,2,0)
    n=g.shape[1]
    st=mus[song]; back=sum(rd(st[k])[:, off*SR:off*SR+n] for k in ('drums','bass','vocals'))
    back=back*(rms(g)/rms(back))*10**(2/20)   # backing 2 dB louder than guitar
    stems={"guitar":g,"backing":back}
    if pianosrc:
        p=sf.read(f"{TD}/{pianosrc}/piano.wav",dtype='float32',always_2d=True)[0].T[:, :n]
        if p.shape[1]<n: p=np.pad(p,((0,0),(0,n-p.shape[1])))
        stems["piano"]=p*(rms(g)/rms(p))*10**(-3/20)
    mix=sum(stems.values()); pk=np.abs(mix).max()
    if pk>0.98:
        stems={k:v*0.98/pk for k,v in stems.items()}; mix=mix*0.98/pk
    for k,v in stems.items(): sf.write(f"{d}/{k}.wav",v.T,SR,subtype='FLOAT')
    sf.write(f"{d}/mix.wav",mix.T,SR,subtype='FLOAT')
    os.system(f"ffmpeg -v error -y -i {d}/mix.wav -b:a 320k {d}/mix.mp3")
    notes=[x for x in gs[tid]['notes'] if x['onset_s']<DUR]
    json.dump({"source":tid,"backing":song,"notes":notes},open(f"{d}/truth.json","w"))
    print(name, n/SR, len(notes))
