set -e
# voice: speech-like bursts (on 2s / off 1s); bgm: pink noise music bed
ffmpeg -hide_banner -loglevel error -y -f lavfi -i "sine=f=180:d=30,volume='if(lt(mod(t,3),2),1,0)':eval=frame,aformat=channel_layouts=stereo" -ar 48000 voice.wav
ffmpeg -hide_banner -loglevel error -y -f lavfi -i "anoisesrc=c=pink:d=30:a=0.3,aformat=channel_layouts=stereo" -ar 48000 bgm.wav
# band-split carve: only 300-3000Hz band of BGM is ducked by voice; lows/highs untouched
time ffmpeg -hide_banner -loglevel error -y -i voice.wav -i bgm.wav -filter_complex "
[0:a]asplit=2[vk][vo];
[1:a]acrossover=split=300 3000:order=4th[lo][mid][hi];
[mid][vk]sidechaincompress=threshold=0.03:ratio=6:attack=15:release=250:makeup=1[midd];
[lo][midd][hi]amix=inputs=3:normalize=0[bed];
[vo][bed]amix=inputs=2:normalize=0,loudnorm=I=-14:TP=-1.0:LRA=11:print_format=summary" mix.wav 2>&1 | grep -E "Input Integrated|Output Integrated|Output True|real" || true
ffmpeg -hide_banner -i mix.wav -af ebur128=peak=true -f null - 2>&1 | grep -A12 Summary | grep -E "I:|Peak:"
