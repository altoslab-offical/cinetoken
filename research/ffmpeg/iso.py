import subprocess,time
def run(name,vf,extra=[]):
    t=time.time(); p=subprocess.run(['ffmpeg','-hide_banner','-loglevel','error','-y','-t','20','-i','A.mp4']+extra+['-vf',vf,'-c:v','h264_videotoolbox','-b:v','12M','-an','o.mp4'],capture_output=True,text=True); e=time.time()-t
    print(f"{name:52s} {20/e:5.1f}x realtime {p.stderr[-150:]}",flush=True)
run('format only','format=yuv420p')
run('punch-in scale eval=frame (bicubic)',"scale=w='trunc(1920*(1+0.15*min(t/2\\,1))/2)*2':h=-2:eval=frame,crop=1920:1080")
run('punch-in via zoompan-free crop+scale (crop eval)',"crop=w='1920/(1+0.15*min(t/2\\,1))':h='1080/(1+0.15*min(t/2\\,1))',scale=1920:1080:flags=bicubic")
run('lut3d tetrahedral','lut3d=warm.cube:interp=tetrahedral')
run('lut3d nearest','lut3d=warm.cube:interp=nearest')
run('noise c0s=9 t+u','noise=c0s=9:c0f=t+u')
run('noise on luma only, all threads','noise=c0s=9:c0f=t+u',['-filter_threads','8'])
run('scale_vt (GPU) punch-in fixed 1.15 + crop','crop=1670:940,format=nv12,hwupload,scale_vt=w=1920:h=1080,hwdownload,format=nv12')
