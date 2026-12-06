import {encode} from 'gpt-tokenizer/encoding/o200k_base';
import {encode as toon} from '@toon-format/toon';
import fs from 'fs';
let seed=7; const rnd=()=>{seed=(seed*16807)%2147483647; return seed/2147483647;};
const pick=a=>a[Math.floor(rnd()*a.length)];
const zh='聯準會利率通膨市場資金流動債務風險投資人華爾街銀行危機數據報告成長衰退美元黃金股市政策預期壓力'.split('');
const sent=n=>Array.from({length:n},()=>pick(zh)).join('');
const cams=['push_slow','push_fast','pull_slow','pan_l','pan_r','drift','punch_115','parallax','static','shake_hit'];
const cuts=['hard','hard','hard','j0.4','l0.3','whip_l','xzoom','glitch','luma','fade_burn'];
const mgs=['title','lower3','hl_paper','chart_line','counter','chapter','quote_card','split'];
const sfxs=['whoosh','hit_sub','riser','pop','paper','tick','shutter','braam'];
// ---------- build canonical edit: 8 min, 60 shots, 15 mg ----------
const N=60, TOTAL=480; let t=0; const shots=[];
const sentences=[]; // spoken sentences ~ 120 sentences over 8 min
let st=0.2; for(let i=0;i<120;i++){const d=2+rnd()*3; const text=sent(8+Math.floor(rnd()*14)); sentences.push({id:'s'+String(i+1).padStart(3,'0'),start:+st.toFixed(3),end:+(st+d).toFixed(3),text}); st+=d+0.15+rnd()*0.4;}
const mgIdx=new Set(); while(mgIdx.size<15) mgIdx.add(Math.floor(rnd()*N));
let si=0;
for(let i=0;i<N;i++){ const k=1+Math.floor(rnd()*3); const talk=sentences.slice(si,si+k); si=Math.min(si+k,119);
  const dur=talk.reduce((a,s)=>a+(s.end-s.start),0);
  const mg=mgIdx.has(i)?{type:pick(mgs),text:sent(6+Math.floor(rnd()*6)),data:rnd()<0.3?[100,240,580]:null}:null;
  const sfx=rnd()<0.6?[pick(sfxs)]:[]; if(rnd()<0.2) sfx.push(pick(sfxs));
  shots.push({i,talk,vis:(rnd()<0.5?'b_':'v_')+'clip'+String(Math.floor(rnd()*40)).padStart(2,'0'),cam:pick(cams),cut:pick(cuts),mg,sfx,start:+t.toFixed(3),dur:+dur.toFixed(3)}); t+=dur; }
const ease='cubic-bezier(0.22,1,0.36,1)';
// ---------- A. Remotion TSX ----------
let A=`import {AbsoluteFill,Sequence,OffthreadVideo,Audio,interpolate,Easing,useCurrentFrame,staticFile} from 'remotion';\nimport {LowerThird,TitleImpact,PaperHighlight,LineChart,Counter,ChapterCard,QuoteCard,SplitScreen,Captions} from './components';\nimport {LUT,FilmGrain} from './fx';\nconst FPS=30;\nexport const Video:React.FC=()=>{\n  const frame=useCurrentFrame();\n  return (<AbsoluteFill style={{backgroundColor:'black'}}>\n    <LUT src={staticFile('luts/kodak2383.cube')} intensity={0.85}>\n`;
for(const s of shots){ const from=Math.round(s.start*30), d=Math.round(s.dur*30);
  const camExpr={push_slow:`scale: interpolate(frame-${from},[0,${d}],[1,1.08],{easing:Easing.bezier(0.22,1,0.36,1),extrapolateRight:'clamp'})`,push_fast:`scale: interpolate(frame-${from},[0,${Math.round(d/3)}],[1,1.15],{easing:Easing.bezier(0.22,1,0.36,1),extrapolateRight:'clamp'})`}[s.cam]||`transform: \`translateX(\${interpolate(frame-${from},[0,${d}],[0,-40],{easing:Easing.bezier(0.22,1,0.36,1),extrapolateRight:'clamp'})}px)\``;
  A+=`      <Sequence from={${from}} durationInFrames={${d}} name="shot-${s.i}">\n        <AbsoluteFill style={{${camExpr}}}>\n          <OffthreadVideo src={staticFile('media/${s.vis}.mp4')} startFrom={${Math.round(rnd()*300)}} muted />\n        </AbsoluteFill>\n`;
  if(s.mg){A+=`        <Sequence from={${Math.round(d*0.2)}} durationInFrames={${Math.round(d*0.7)}}>\n          <${s.mg.type==='lower3'?'LowerThird':s.mg.type==='chart_line'?'LineChart':'TitleImpact'} text="${s.mg.text}" ${s.mg.data?`data={[${s.mg.data.map((v,j)=>`{x:${2022+j*2},y:${v}}`).join(',')}]}`:''} accent="#E8B04B" font="Noto Sans TC" enterEasing={[0.22,1,0.36,1]} />\n        </Sequence>\n`;}
  for(const x of s.sfx) A+=`        <Audio src={staticFile('sfx/${x}_0${1+Math.floor(rnd()*6)}.wav')} startFrom={0} volume={0.7} playbackRate={${(0.96+rnd()*0.08).toFixed(3)}} />\n`;
  A+=`      </Sequence>\n`; }
A+=`      <FilmGrain opacity={0.12} />\n    </LUT>\n    <Audio src={staticFile('voice/main.wav')} />\n    <Audio src={staticFile('bgm/tension_01.mp3')} volume={(f)=>interpolate(f,[0,30],[0,0.25])} />\n    <Captions src={staticFile('captions.json')} />\n  </AbsoluteFill>);\n};\n`;
// ---------- B. explicit timeline JSON (no presets; what an agent writes for an FFmpeg/OTIO-like engine) ----------
const B={fps:30,width:1920,height:1080,grade:{lut:'luts/kodak2383.cube',intensity:0.85,grain:{type:'noise',strength:9,blend:'softlight'}},audio:{voice:{src:'voice/main.wav',chain:[{type:'deesser',i:0.4},{type:'compressor',ratio:3,threshold:-18},{type:'eq',f:200,g:1.5}]},bgm:{src:'bgm/tension_01.mp3',gain_db:-18,duck:{type:'dynamic_eq',low_hz:300,high_hz:3000,depth_db:-6,attack_ms:20,release_ms:250}},master:{lufs:-14,true_peak:-1}},
 tracks:{video:shots.map(s=>({id:'shot_'+s.i,src:'media/'+s.vis+'.mp4',source_in:+(rnd()*10).toFixed(3),timeline_start:s.start,duration:s.dur,
   camera:{type:s.cam,keyframes:[{t:0,scale:1,x:0,y:0,easing:ease},{t:s.dur,scale:s.cam.startsWith('push')?1.08:1,x:s.cam.startsWith('pan')?-40:0,y:0,easing:ease}]},
   transition_in:s.cut==='hard'?null:{type:s.cut,duration:0.4,easing:ease,audio_offset:s.cut.startsWith('j')?-0.4:s.cut.startsWith('l')?0.3:0}})),
 overlays:shots.filter(s=>s.mg).map(s=>({component:s.mg.type,start:+(s.start+s.dur*0.2).toFixed(3),duration:+(s.dur*0.7).toFixed(3),props:{text:s.mg.text,data:s.mg.data,font:'Noto Sans TC',accent:'#E8B04B',enter:{type:'slide_up',duration:0.5,easing:ease},exit:{type:'fade',duration:0.3,easing:ease}}})),
 sfx:shots.flatMap(s=>s.sfx.map(x=>({src:'sfx/'+x+'_0'+(1+Math.floor(rnd()*6))+'.wav',at:s.start,offset_ms:-Math.round(200+rnd()*300),gain_db:+(-6+rnd()*3-1.5).toFixed(2),pitch:+(0.96+rnd()*0.08).toFixed(3)}))),
 captions:sentences.map(s=>({start:s.start,end:s.end,text:s.text,style:'kinetic_keyword'}))}};
const Bs=JSON.stringify(B,null,2);
// ---------- C. compact JSON with presets (same semantics as CineDSL) ----------
const C={meta:{rig:'docu_thriller',aspect:'16:9',bgm:'bgm_tension_01'},shots:shots.map(s=>({talk:s.talk.length>1?s.talk[0].id+'..'+s.talk.at(-1).id:s.talk[0].id,vis:s.vis,cam:s.cam,cut:s.cut,mg:s.mg?s.mg.type+':'+s.mg.text+(s.mg.data?'|'+s.mg.data.join('/'):''):'-',sfx:s.sfx.join('+')||'-'}))};
const Cs=JSON.stringify(C);
// ---------- D. CineDSL TOON ----------
const Ds=toon(C);
// ---------- Input side: raw word-level transcript JSON vs manifest.toon ----------
const words=[]; for(const s of sentences){ const n=s.text.length; for(let j=0;j<n;j++){ const ws=s.start+(s.end-s.start)*j/n; words.push({word:s.text[j],start:+ws.toFixed(3),end:+(ws+(s.end-s.start)/n).toFixed(3),score:+(0.7+rnd()*0.3).toFixed(3)});}}
const rawIn=JSON.stringify({segments:sentences.map(s=>({start:s.start,end:s.end,text:s.text,words:words.filter(w=>w.start>=s.start&&w.start<s.end)}))},null,2);
const man={talk:sentences.map(s=>({id:s.id,dur:+(s.end-s.start).toFixed(1),text:s.text})),clips:Array.from({length:40},(_,i)=>({id:(i%2?'b_':'v_')+'clip'+String(i).padStart(2,'0'),dur:+(3+rnd()*20).toFixed(1),tags:sent(4)}))};
const manT=toon(man);
const out={'A Remotion TSX':A,'B 顯式時間軸 JSON (pretty)':Bs,'B2 顯式時間軸 JSON (minified)':JSON.stringify(B),'C 預設語意 JSON (minified)':Cs,'D CineDSL TOON':Ds};
console.log('== OUTPUT (AI 要生成的時間軸)');
for(const[k,v] of Object.entries(out)) console.log(k.padEnd(28),String(encode(v).length).padStart(7),'tok', (encode(v).length/encode(Ds).length).toFixed(1)+'x of D');
console.log('== INPUT (AI 要讀的素材索引)');
for(const[k,v] of Object.entries({'WhisperX 字級 JSON':rawIn,'manifest.toon (句級ID)':manT})) console.log(k.padEnd(28),String(encode(v).length).padStart(7),'tok');
fs.writeFileSync('sample_D.toon',Ds); fs.writeFileSync('sample_manifest.toon',manT);
console.log('\nshots',N,'mg',shots.filter(s=>s.mg).length,'sfx',shots.reduce((a,s)=>a+s.sfx.length,0),'sentences',sentences.length,'words',words.length,'dur',t.toFixed(0)+'s');
