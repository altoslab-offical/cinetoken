import subprocess,re
def mv(f,ss,d,af):
    o=subprocess.run(['ffmpeg','-nostdin','-hide_banner','-ss',str(ss),'-t',str(d),'-i',f,'-af',af+',volumedetect','-f','null','-'],capture_output=True,text=True).stderr
    return float(re.search(r'mean_volume: (\S+)',o).group(1))
bands={'low <150Hz':'lowpass=f=150,lowpass=f=150','mid 700-1.5k':'highpass=f=700,highpass=f=700,lowpass=f=1500,lowpass=f=1500','high >6k':'highpass=f=6000,highpass=f=6000'}
for f,lab in [('bed.wav','band-split carve (CineToken)'),('bed_broad.wav','broadband sidechain duck')]:
    r=[]
    for b,af in bands.items():
        on=mv(f,0.5,1.4,af)-mv('bgm.wav',0.5,1.4,af); off=mv(f,2.5,0.4,af)-mv('bgm.wav',2.5,0.4,af); r.append(f'{b}: {on-off:+.1f}dB')
    print(f'{lab:30s}', ' | '.join(r))
