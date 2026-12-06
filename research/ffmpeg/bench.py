import subprocess,time,sys
VF="scale=w='trunc(1920*(1+0.15*(3*pow(min(t/2\\,1)\\,2)-2*pow(min(t/2\\,1)\\,3)))/2)*2':h=-2:eval=frame,crop=1920:1080,lut3d=warm.cube,noise=c0s=9:c0f=t+u,format=yuv420p"
def run(name,args,dur=60):
    t=time.time(); p=subprocess.run(['ffmpeg','-hide_banner','-loglevel','error','-y']+args,capture_output=True,text=True); e=time.time()-t
    print(f"{name:58s} {e:6.2f}s  {dur/e:5.1f}x realtime  {'ERR '+p.stderr[-200:] if p.returncode else ''}",flush=True)
enc={'h264_videotoolbox':['-c:v','h264_videotoolbox','-b:v','12M'],'hevc_videotoolbox':['-c:v','hevc_videotoolbox','-b:v','8M','-tag:v','hvc1'],'libx264 veryfast':['-c:v','libx264','-preset','veryfast','-crf','18']}
run('decode only (baseline)',['-i','A.mp4','-f','null','-'])
for k,v in enc.items(): run('base plate (punch-in+LUT+grain) -> '+k,['-i','A.mp4','-vf',VF]+v+['-an','o.mp4'])
run('xfade whip-ish (hblur wipe) 2 clips 0.5s -> h264_vt',['-i','A.mp4','-i','B.mp4','-filter_complex','[0][1]xfade=transition=hblur:duration=0.5:offset=29.5,format=yuv420p']+enc['h264_videotoolbox']+['-an','o.mp4'])
# raw RGBA pipe: simulate Chrome-rendered overlay frames streamed via stdin into compositor
t=time.time()
gen=subprocess.Popen(['ffmpeg','-hide_banner','-loglevel','error','-f','lavfi','-i','color=c=black@0.0:s=1920x1080:r=30:d=60,format=rgba,drawbox=x=100:y=800:w=900:h=140:color=yellow@0.8:t=fill','-f','rawvideo','-pix_fmt','rgba','-'],stdout=subprocess.PIPE)
comp=subprocess.run(['ffmpeg','-hide_banner','-loglevel','error','-y','-i','A.mp4','-f','rawvideo','-pix_fmt','rgba','-s','1920x1080','-r','30','-i','-','-filter_complex','[0][1]overlay=format=auto,lut3d=warm.cube,format=yuv420p']+enc['h264_videotoolbox']+['-an','o.mp4'],stdin=gen.stdout,capture_output=True,text=True)
e=time.time()-t; print(f"{'raw RGBA pipe overlay (8.3MB/frame) -> h264_vt':58s} {e:6.2f}s  {60/e:5.1f}x realtime {comp.stderr[-200:]}")
# ProRes 4444 intermediate path
run('encode overlay ProRes4444 (prores_ks)',['-f','lavfi','-i','color=c=black@0.0:s=1920x1080:r=30:d=60,format=rgba,drawbox=x=100:y=800:w=900:h=140:color=yellow@0.8:t=fill','-c:v','prores_ks','-profile:v','4444','-pix_fmt','yuva444p10le','ov.mov'])
run('encode overlay VP9 alpha WebM (cpu-used 8)',['-f','lavfi','-i','color=c=black@0.0:s=1920x1080:r=30:d=60,format=rgba,drawbox=x=100:y=800:w=900:h=140:color=yellow@0.8:t=fill','-c:v','libvpx-vp9','-pix_fmt','yuva420p','-deadline','realtime','-cpu-used','8','-b:v','2M','ov.webm'])
run('composite ProRes4444 overlay -> h264_vt',['-i','A.mp4','-i','ov.mov','-filter_complex','[0][1]overlay=format=auto,format=yuv420p']+enc['h264_videotoolbox']+['-an','o.mp4'])
