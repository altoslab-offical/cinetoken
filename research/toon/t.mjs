import {decode} from '@toon-format/toon'; import fs from 'fs';
for (const f of ['brief.toon','fixed.toon']) { try { const r=decode(fs.readFileSync(f,'utf8')); console.log(f,'OK rows=',r.shots?.length, JSON.stringify(r.shots?.[0]??r).slice(0,200)); } catch(e){ console.log(f,'ERROR:',e.message);} }
