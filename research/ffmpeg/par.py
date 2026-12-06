import subprocess,time
VF="scale=w='trunc(1920*(1+0.15*min(t/2\\,1))/2)*2':h=-2:eval=frame,crop=1920:1080,lut3d=warm.cube,noise=c0s=9:c0f=t+u,format=yuv420p"
ENC=['-c:v','h264_videotoolbox','-b:v','12M','-prio_speed','1','-g','60','-bf','0']
def seg(i,ss,d): return ['ffmpeg','-hide_banner','-loglevel','error','-y','-ss',str(ss),'-t',str(d),'-i','A.mp4','-vf',VF]+ENC+['-an',f'seg{i}.mp4']
t=time.time(); subprocess.run(['ffmpeg','-hide_banner','-loglevel','error','-y','-t','20','-i','A.mp4','-c:v','h264_videotoolbox','-b:v','12M','-prio_speed','1','-an','o.mp4']); print('format-only w/ prio_speed  %.1fx'%(20/(time.time()-t)))
for n in (1,4,6):
    t=time.time(); ps=[subprocess.Popen(seg(i,i*(60/n),60/n)) for i in range(n)]; [p.wait() for p in ps]; e=time.time()-t
    print(f'{n} parallel segments, full chain, 60s total: {e:5.1f}s = {60/e:4.1f}x realtime',flush=True)
# concat demuxer stream copy (the ct_patch path)
open('list.txt','w').write(''.join(f"file 'seg{i}.mp4'\n" for i in range(6)))
t=time.time(); subprocess.run(['ffmpeg','-hide_banner','-loglevel','error','-y','-f','concat','-safe','0','-i','list.txt','-c','copy','joined.mp4']); print('concat -c copy: %.2fs'%(time.time()-t))
pr=lambda f,e: subprocess.run(['ffprobe','-v','error','-count_frames','-select_streams','v:0','-show_entries',e,'-of','csv=p=0',f],capture_output=True,text=True).stdout.strip()
print('joined frames:',pr('joined.mp4','stream=nb_read_frames'),'(expect 1800)  duration:',pr('joined.mp4','format=duration'))
