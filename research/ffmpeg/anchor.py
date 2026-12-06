"""Prototype: detect anchor_ms for an SFX using only ffmpeg (10ms RMS envelope)."""
import subprocess,re,sys
def envelope(path,win=480):
    cmd=['ffmpeg','-hide_banner','-nostats','-i',path,'-af',f'aformat=channel_layouts=mono,asetnsamples=n={win}:p=0,astats=metadata=1:reset=1,ametadata=print:key=lavfi.astats.Overall.RMS_level:file=-','-f','null','-']
    out=subprocess.run(cmd,capture_output=True,text=True).stdout
    ts=[float(x) for x in re.findall(r'pts_time:([\d.]+)',out)]
    db=[float(x) if x not in('-inf','inf') else -120.0 for x in re.findall(r'RMS_level=(\S+)',out)]
    return ts,db
def anchor(path,kind):
    ts,db=envelope(path)
    # smooth 3-tap
    sm=[sum(db[max(0,i-1):i+2])/len(db[max(0,i-1):i+2]) for i in range(len(db))]
    pk=max(range(len(sm)),key=lambda i:sm[i])
    if kind=='onset':  # first frame within 6 dB of the max
        pk=next(i for i,v in enumerate(sm) if v>=sm[pk]-6)
    return round(ts[pk]*1000), round(sm[pk],1), round(ts[-1]*1000)
if __name__=='__main__':
    print(anchor(sys.argv[1],sys.argv[2] if len(sys.argv)>2 else 'peak'))
